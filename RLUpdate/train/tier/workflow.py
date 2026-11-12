"""Frozen-detector FP32 TierPPO workflow with injectable local-test seams."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
import hashlib
import itertools
import math
import random
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.data import DataLoader, RandomSampler

from RLUpdate.catalog.builder import DEFAULT_ROUTE_CONFIGS
from RLUpdate.catalog.models import ActionCatalog, ObjectiveRoute, TIER_COUNT
from RLUpdate.catalog.provenance import sha256_file
from RLUpdate.catalog.serialization import load_action_catalog
from RLUpdate.policy.catalog_context import build_catalog_context
from RLUpdate.policy.ccm_factory import build_existing_ccm
from RLUpdate.policy.complexity_targets import compute_image_complexity_from_targets
from RLUpdate.policy.pair_reward import compute_pair_reward
from RLUpdate.policy.tier_agent import TierPPOAgent
from RLUpdate.progress_reporting import BatchProgressReporter
from RLUpdate.runtime.controller import TierPairController
from RLUpdate.runtime.pair_executor import DetectorPairExecutor
from RLUpdate.src.complexity import compute_ccm_aux_targets
from RLUpdate.src.modeling import get_model_spec
from RLUpdate.src.ppo import compute_gae, ppo_clipped_actor_critic_loss
from RLUpdate.src.rollout import PPOTransition, PPOTransitionBuffer
from RLUpdate.src.trained_modules import (
    detector_identity_path,
    load_dynamic_backbone_modules,
    load_pretrained_ccm,
)
from RLUpdate.train.artifacts import (
    build_router_artifact,
    build_training_checkpoint,
    load_training_catalogs,
    save_router_artifact,
)
from RLUpdate.train.config import (
    TrainConfig,
    log_dir,
    save_checkpoint_artifact,
    write_final_report,
    write_train_log,
)

if TYPE_CHECKING:
    from RLUpdate.src.complexity import ComplexityOutput


@dataclass(frozen=True)
class _RolloutMetrics:
    rewards: tuple[float, ...]
    task_deltas: tuple[float, ...]
    quality_scores: tuple[float, ...]
    latency_scores: tuple[float, ...]
    detection_totals: tuple[float, ...]
    classification_losses: tuple[float, ...]
    bbox_losses: tuple[float, ...]
    giou_losses: tuple[float, ...]
    tier_counts: Mapping[str, int]
    pair_counts: Mapping[str, int]
    route_counts: Mapping[str, int]
    catalog_hashes: tuple[str, ...]

    def as_dict(self) -> dict[str, object]:
        count = max(1, len(self.rewards))
        return {
            "reward_mean": sum(self.rewards) / count,
            "task_delta_mean": sum(self.task_deltas) / count,
            "quality_score_mean": sum(self.quality_scores) / count,
            "latency_score_mean": sum(self.latency_scores) / count,
            "selected_detection_total_mean": sum(self.detection_totals) / count,
            "selected_classification_loss_mean": sum(self.classification_losses) / count,
            "selected_bbox_loss_mean": sum(self.bbox_losses) / count,
            "selected_giou_loss_mean": sum(self.giou_losses) / count,
            "tier_distribution": dict(sorted(self.tier_counts.items())),
            "pair_distribution": dict(sorted(self.pair_counts.items())),
            "route_distribution": dict(sorted(self.route_counts.items())),
            "catalog_hashes": list(self.catalog_hashes),
            # Sampling mode deliberately has no confidence fallback. The value is
            # recorded so training and deterministic evaluation cannot be conflated.
            "fallback_count": 0,
        }


def _move_targets_to_device(targets: Sequence[Mapping[str, Any]], device: torch.device) -> list[dict[str, Any]]:
    return [
        {
            key: value.to(device) if torch.is_tensor(value) else value
            for key, value in target.items()
        }
        for target in targets
    ]


def _unwrap_detector(wrapper: Any) -> nn.Module:
    outer_model = getattr(wrapper, "model", wrapper)
    inner_model = getattr(outer_model, "model", None)
    detector = inner_model if isinstance(inner_model, nn.Module) else outer_model
    if not isinstance(detector, nn.Module):
        raise ValueError("model_builder must return an object containing an nn.Module detector")
    return detector


def _wrapper_model_args(wrapper: Any) -> Any:
    outer_model = getattr(wrapper, "model", wrapper)
    model_args = getattr(outer_model, "args", None)
    if model_args is None:
        raise ValueError("production model wrapper must expose model.args")
    return model_args


def build_train_loader(config: TrainConfig, wrapper: Any) -> DataLoader:
    """构建 TierPPO 唯一的数据路径，并把检测器 rollout 固定为单图。"""

    from rfdetr.datasets import build_dataset
    from rfdetr.util import misc as detector_misc

    model_args = _wrapper_model_args(wrapper)
    model_args.dataset_file = "coco"
    model_args.dataset_dir = str(config.dataset.dir)
    model_args.coco_path = str(config.dataset.dir)
    model_args.device = str(config.runtime.device)
    model_args.batch_size = 1
    model_args.num_workers = int(config.runtime.num_workers)
    model_args.square_resize_div_64 = True
    resolution = int(getattr(getattr(wrapper, "model", wrapper), "resolution"))
    dataset = build_dataset(image_set="train", args=model_args, resolution=resolution)
    return DataLoader(
        dataset,
        batch_size=1,
        sampler=RandomSampler(dataset),
        drop_last=False,
        collate_fn=detector_misc.collate_fn,
        num_workers=int(config.runtime.num_workers),
    )


def build_criterion(config: TrainConfig, wrapper: Any) -> Any:
    del config
    from rfdetr.models import build_criterion_and_postprocessors

    criterion, _ = build_criterion_and_postprocessors(_wrapper_model_args(wrapper))
    return criterion


_FINAL_TASK_LOSS_NAMES = ("loss_ce", "loss_bbox", "loss_giou", "loss_mask_ce", "loss_mask_dice")
_EXCLUDED_LOSS_NAMES = frozenset({"class_error", "cardinality_error"})
_AUX_LOSS_SUFFIX = re.compile(r"_(\d+|enc)$")


def _weighted_detection_losses(
    criterion: Any, outputs: Mapping[str, Any], targets: Sequence[Mapping[str, Any]]
) -> dict[str, Tensor]:
    # 只对最终层输出做 Hungarian 匹配；aux/enc 层损失会让 total 随执行深度漂移。
    final_outputs = {
        name: value
        for name, value in outputs.items()
        if name not in {"aux_outputs", "enc_outputs"}
    }
    losses = criterion(final_outputs, targets)
    if not isinstance(losses, Mapping):
        raise ValueError("criterion must return a mapping of named losses")
    weight_dict = getattr(criterion, "weight_dict", {}) or {}
    def _kept(name: str) -> bool:
        return name not in _EXCLUDED_LOSS_NAMES and _AUX_LOSS_SUFFIX.search(name) is None

    if weight_dict:
        weighted = {
            name: value * float(weight_dict[name])
            for name, value in losses.items()
            if torch.is_tensor(value) and name in weight_dict and name in _FINAL_TASK_LOSS_NAMES
        }
    else:
        # 单元测试桩 criterion 没有 weight_dict；保留非日志/非 aux 的张量项。
        weighted = {
            name: value
            for name, value in losses.items()
            if torch.is_tensor(value) and _kept(name)
        }
    if not weighted:
        raise ValueError("criterion returned no tensor losses")
    total = torch.stack([value.reshape(()) for value in weighted.values()]).sum()
    if not torch.isfinite(total):
        raise ValueError("detector criterion produced a nonfinite loss")
    def grouped(fragment: str) -> Tensor:
        values = [value.reshape(()) for name, value in weighted.items() if fragment in name]
        return torch.stack(values).sum() if values else torch.zeros_like(total)
    return {
        "total": total,
        "classification": grouped("loss_ce"),
        "bbox": grouped("loss_bbox"),
        "giou": grouped("loss_giou"),
    }


def _frozen_parameter_hash(parameters: Sequence[tuple[str, nn.Parameter]]) -> str:
    digest = hashlib.sha256()
    for name, parameter in parameters:
        tensor = parameter.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _strip_single_image_batch(value: Tensor | None) -> Tensor | None:
    if value is None:
        return None
    if value.shape[0] != 1:
        raise ValueError("TierPPO rollout tensors must contain exactly one image")
    return value.detach().squeeze(0)


def _tier_collapse_penalty(logits: Tensor, coefficient: float) -> Tensor:
    if coefficient <= 0.0:
        return torch.zeros((), dtype=torch.float32, device=logits.device)
    if logits.dim() != 2 or logits.shape[1] != TIER_COUNT:
        raise ValueError("TierRouter logits must be [batch, four_tiers] for collapse control")
    distribution = torch.softmax(logits, dim=-1).mean(dim=0)
    uniform = torch.full_like(distribution, 1.0 / TIER_COUNT)
    return F.mse_loss(distribution, uniform) * float(coefficient)


class TierPPOWorkflow:
    """在检测器不可变的前提下训练 Router、CCM 与训练期 Critic。

    选择 Pair 的检测损失只用于产生奖励；检测器参数永不反向传播，避免把性能跳变
    从“固定模型的设备属性”变成“训练中变化的模型属性”。
    """

    def __init__(
        self,
        *,
        config: TrainConfig,
        catalog_loader: Callable[[Path], ActionCatalog] = load_action_catalog,
        model_builder: Callable[..., Any],
        data_loader_builder: Callable[..., Iterable[tuple[Any, Sequence[Mapping[str, Any]]]]],
        criterion_builder: Callable[..., Any],
    ) -> None:
        if config.mode != "tier_ppo":
            raise ValueError("TierPPOWorkflow requires a tier_ppo TrainConfig")
        self.config = config
        self.catalog_loader = catalog_loader
        self.model_builder = model_builder
        self.data_loader_builder = data_loader_builder
        self.criterion_builder = criterion_builder
        self.device = torch.device(config.runtime.device)
        self.catalogs: tuple[ActionCatalog, ...] = ()
        self.detector: nn.Module | None = None
        self.agent: TierPPOAgent | None = None
        self.controller: TierPairController | None = None
        self.criterion: Any | None = None
        self.data_loader: Iterable[tuple[Any, Sequence[Mapping[str, Any]]] | Any] | None = None
        self.optimizer: torch.optim.Optimizer | None = None
        self._frozen_detector_parameters: tuple[tuple[str, nn.Parameter], ...] = ()
        self._frozen_detector_hash: str | None = None
        self._initial_trainable_state: dict[str, Tensor] = {}
        self.trainable_parameters_changed = False

    def _build_complexity_module(self, feature_dim: int) -> nn.Module | None:
        tier = self.config.tier_ppo
        return build_existing_ccm(
            feature_dim=feature_dim,
            variant=tier.ccm_variant,
            hidden_channels=tier.ccm_hidden_channels,
            use_ccm=tier.use_ccm,
        )

    def initialize(self) -> None:
        """加载兼容 Catalog/检测器，冻结检测器并装配 FP32 训练对象。"""
        if self.agent is not None:
            return
        torch.manual_seed(int(self.config.runtime.seed))
        self.catalogs = load_training_catalogs(
            self.config.tier_ppo.catalog_paths,
            expected_model_size=self.config.model.size,
            routes=self.config.tier_ppo.routes,
            loader=self.catalog_loader,
        )
        detector_artifact = detector_identity_path(
            self.config.model.base_detector_pth,
            self.config.model.backbone_modules_pth,
        )
        detector_hash = sha256_file(detector_artifact)
        if detector_hash != self.catalogs[0].metadata.detector_artifact_hash:
            raise ValueError("detector artifact hash does not match the ActionCatalog")
        wrapper = self.model_builder(
            self.config.model.size,
            num_classes=90,
            pretrain_weights=self.config.model.base_detector_pth,
            device=str(self.device),
        )
        if self.config.model.backbone_modules_pth is not None:
            load_dynamic_backbone_modules(
                wrapper,
                self.config.model.backbone_modules_pth,
                base_detector_pth=self.config.model.base_detector_pth,
                expected_model_size=self.config.model.size,
            )
        self.detector = _unwrap_detector(wrapper).to(self.device).float().eval()
        self.detector.requires_grad_(False)
        self._frozen_detector_parameters = tuple(self.detector.named_parameters())
        self._frozen_detector_hash = _frozen_parameter_hash(self._frozen_detector_parameters)

        feature_dim = int(get_model_spec(self.config.model.size).config_cls()().hidden_dim)
        complexity_module = self._build_complexity_module(feature_dim)
        if self.config.tier_ppo.ccm_checkpoint_pth is not None:
            if complexity_module is None:
                raise ValueError("CCM checkpoint requires an enabled complexity module")
            if self.config.model.backbone_modules_pth is None:
                raise ValueError("CCM checkpoint requires model.backbone_modules_pth")
            load_pretrained_ccm(
                complexity_module,
                self.config.tier_ppo.ccm_checkpoint_pth,
                base_detector_pth=self.config.model.base_detector_pth,
                backbone_modules_pth=self.config.model.backbone_modules_pth,
                expected_model_size=self.config.model.size,
                expected_variant=self.config.tier_ppo.ccm_variant,
                expected_input_source=self.config.tier_ppo.complexity_input_source,
                expected_hidden_channels=self.config.tier_ppo.ccm_hidden_channels,
            )
        self.agent = TierPPOAgent(
            feature_dim=feature_dim,
            hidden_dim=max(128, feature_dim // 2),
            complexity_module=complexity_module,
            complexity_bypass_threshold=self.config.tier_ppo.complexity_bypass_threshold,
            complexity_input_source=self.config.tier_ppo.complexity_input_source,
            use_state_spatial_encoder=self.config.tier_ppo.use_state_spatial_encoder,
        ).to(self.device).float()
        self.controller = TierPairController(
            agent=self.agent,
            catalog=self.catalogs[0],
            route=self.config.tier_ppo.routes[0],
            margin_threshold=self.config.tier_ppo.margin_threshold,
        )
        if not hasattr(self.detector, "set_pair_controller"):
            raise ValueError("detector must implement set_pair_controller for calibrated TierPPO")
        self.detector.set_pair_controller(self.controller)
        self.criterion = self.criterion_builder(self.config, wrapper)
        if hasattr(self.criterion, "to"):
            self.criterion = self.criterion.to(self.device)
        if hasattr(self.criterion, "eval"):
            self.criterion.eval()
        self.data_loader = self.data_loader_builder(self.config, wrapper)
        self.optimizer = torch.optim.AdamW(self.agent.parameters(), lr=float(self.config.tier_ppo.learning_rate))
        self._initial_trainable_state = {
            name: value.detach().clone() for name, value in self.agent.state_dict().items()
        }
        if self.agent.router.actor.out_features != TIER_COUNT:
            raise ValueError("TierRouter actor must emit exactly four logits")
        if any(parameter.dtype != torch.float32 for parameter in self.agent.parameters()):
            raise ValueError("TierPPO router and critic parameters must be float32")

    def _next_batches(self, steps: int) -> Iterable[tuple[Any, Sequence[Mapping[str, Any]]]]:
        if self.data_loader is None:
            raise RuntimeError("TierPPOWorkflow is not initialized")
        iterator = iter(self.data_loader)
        for _ in range(steps):
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(self.data_loader)
                batch = next(iterator)
            if not isinstance(batch, tuple) or len(batch) != 2:
                raise ValueError("TierPPO dataloader must yield (samples, targets)")
            yield batch

    def _collect_rollout(
        self, rng: random.Random, reporter: BatchProgressReporter
    ) -> tuple[PPOTransitionBuffer, _RolloutMetrics]:
        """采集单图 rollout：采样 tier、执行 Pair、对 tier-3 参考 Pair 计算奖励。"""
        if self.detector is None or self.controller is None or self.agent is None or self.criterion is None:
            raise RuntimeError("TierPPOWorkflow is not initialized")
        buffer = PPOTransitionBuffer()
        rewards: list[float] = []
        task_deltas: list[float] = []
        quality_scores: list[float] = []
        latency_scores: list[float] = []
        detection_totals: list[float] = []
        classification_losses: list[float] = []
        bbox_losses: list[float] = []
        giou_losses: list[float] = []
        tier_counts: Counter[str] = Counter()
        pair_counts: Counter[str] = Counter()
        route_counts: Counter[str] = Counter()
        seen_catalog_hashes: set[str] = set()
        self.detector.eval()
        self.controller.train()

        for index, (samples, targets) in enumerate(self._next_batches(self.config.tier_ppo.rollout_steps)):
            batch_started_at, data_time = reporter.begin_batch()
            tensors = getattr(samples, "tensors", None)
            if tensors is None or int(tensors.shape[0]) != 1 or len(targets) != 1:
                raise ValueError("TierPPO rollout requires exactly one image and one target")
            active_catalog = rng.choice(self.catalogs)
            active_route = ObjectiveRoute(rng.choice(self.config.tier_ppo.routes))
            self.controller.set_active_catalog(active_catalog, active_route)
            moved_samples = samples.to(self.device)
            moved_targets = _move_targets_to_device(targets, self.device)
            with torch.no_grad():
                selected_outputs = self.detector(moved_samples, targets=None)
                routing_meta = selected_outputs.get("routing_meta")
                if not isinstance(routing_meta, Mapping):
                    raise ValueError("detector must return routing_meta during controller rollout")
                action = routing_meta.get("action_dict")
                if not isinstance(action, Mapping):
                    raise ValueError("routing_meta must include the resolved tier action")
                raw_tier = torch.as_tensor(action["raw_tier_action"], device=self.device, dtype=torch.long).reshape(())
                executed_tier = torch.as_tensor(action["executed_tier"], device=self.device, dtype=torch.long).reshape(())
                if raw_tier.item() != executed_tier.item():
                    raise ValueError("training rollout must execute the raw sampled tier without fallback")
                selected_pair = active_catalog.resolve(active_route, int(executed_tier.item()))
                reference_pair = active_catalog.resolve(active_route, TIER_COUNT - 1)
                reference_outputs = DetectorPairExecutor(self.detector).execute(
                    moved_samples,
                    reference_pair.key,
                    targets=None,
                )
                selected_losses = _weighted_detection_losses(self.criterion, selected_outputs, moved_targets)
                reference_losses = _weighted_detection_losses(self.criterion, reference_outputs, moved_targets)
                selected_loss = selected_losses["total"]
                reference_loss = reference_losses["total"]
                fastest_latency = min(
                    active_catalog.resolve(active_route, tier).latency_p50_ms
                    for tier in range(TIER_COUNT)
                )
                reward = compute_pair_reward(
                    selected_loss=selected_loss,
                    reference_loss=reference_loss,
                    selected_latency_ms=selected_pair.latency_p50_ms,
                    reference_latency_ms=reference_pair.latency_p50_ms,
                    fastest_latency_ms=fastest_latency,
                    route=DEFAULT_ROUTE_CONFIGS[active_route],
                    quality_temperature=self.config.tier_ppo.quality_temperature,
                    image_quality_tolerance=self.config.tier_ppo.image_quality_tolerance,
                    quality_penalty_coef=self.config.tier_ppo.quality_penalty_coef,
                    routing_overhead_ms=self.config.tier_ppo.routing_overhead_ms,
                )
            state = _strip_single_image_batch(routing_meta.get("state_feature"))
            if state is None:
                raise ValueError("routing_meta must retain the single-image state feature")
            complexity_input = _strip_single_image_batch(routing_meta.get("complexity_input"))
            complexity_spatial_shapes = routing_meta.get("complexity_spatial_shapes")
            if torch.is_tensor(complexity_spatial_shapes):
                complexity_spatial_shapes = complexity_spatial_shapes.detach()
            aux_targets = compute_ccm_aux_targets(moved_targets) if self.agent.router.uses_complexity else None
            complexity_targets = (
                compute_image_complexity_from_targets(moved_targets).to(self.device)
                if self.agent.router.uses_complexity
                else None
            )
            buffer.add(
                PPOTransition(
                    state=state,
                    raw_action=raw_tier.detach(),
                    action=executed_tier.detach(),
                    old_log_prob=torch.as_tensor(routing_meta["log_prob"], device=self.device).detach().reshape(()),
                    value=torch.as_tensor(routing_meta["value"], device=self.device).detach().reshape(()),
                    reward=reward.reward.detach().reshape(()),
                    done=torch.tensor(index + 1 == self.config.tier_ppo.rollout_steps, device=self.device),
                    complexity_input=complexity_input,
                    complexity_spatial_shapes=complexity_spatial_shapes,
                    complexity_score=(complexity_targets[0].detach() if complexity_targets is not None else None),
                    aux_target=(aux_targets[0].to(self.device).detach() if aux_targets is not None else None),
                    critic_context=build_catalog_context(active_catalog, active_route, like=state).detach(),
                )
            )
            rewards.append(float(reward.reward.item()))
            task_deltas.append(float(reward.task_delta.item()))
            quality_scores.append(float(reward.quality_score.item()))
            latency_scores.append(float(reward.latency_score.item()))
            detection_totals.append(float(selected_losses["total"].item()))
            classification_losses.append(float(selected_losses["classification"].item()))
            bbox_losses.append(float(selected_losses["bbox"].item()))
            giou_losses.append(float(selected_losses["giou"].item()))
            tier_counts[str(int(executed_tier.item()))] += 1
            pair_counts[selected_pair.key.pair_id] += 1
            route_counts[active_route.value] += 1
            seen_catalog_hashes.add(active_catalog.catalog_hash)
            reporter.finish_batch(
                step=index + 1,
                started_at=batch_started_at,
                data_time=data_time,
                losses={
                    "total": selected_losses["total"],
                    "classification": selected_losses["classification"],
                    "bbox": selected_losses["bbox"],
                    "giou": selected_losses["giou"],
                },
                optimizer={"learning_rate": self.optimizer.param_groups[0]["lr"] if self.optimizer else None},
                dynamic={"depth": selected_pair.key.depth, "queries": selected_pair.key.query},
                extra={"phase": "rollout", "reward": f"{float(reward.reward.item()):.4f}"},
            )
        return buffer, _RolloutMetrics(
            rewards=tuple(rewards),
            task_deltas=tuple(task_deltas),
            quality_scores=tuple(quality_scores),
            latency_scores=tuple(latency_scores),
            detection_totals=tuple(detection_totals),
            classification_losses=tuple(classification_losses),
            bbox_losses=tuple(bbox_losses),
            giou_losses=tuple(giou_losses),
            tier_counts=tier_counts,
            pair_counts=pair_counts,
            route_counts=route_counts,
            catalog_hashes=tuple(sorted(seen_catalog_hashes)),
        )

    def _complexity_loss(self, output: "ComplexityOutput | None", minibatch) -> Tensor:
        if output is None or self.agent is None or self.agent.router.complexity_module is None:
            return torch.zeros((), dtype=torch.float32, device=self.device)
        module = self.agent.router.complexity_module
        loss = torch.zeros((), dtype=torch.float32, device=self.device)
        if minibatch.aux_target is not None:
            aux_prediction = module.aux_head(output.embedding)
            loss = loss + F.mse_loss(aux_prediction, minibatch.aux_target.to(self.device, dtype=torch.float32))
        if minibatch.complexity_score is not None:
            scalar_prediction = module.complexity_head(output.embedding.detach()).squeeze(-1)
            loss = loss + F.mse_loss(
                scalar_prediction,
                minibatch.complexity_score.to(self.device, dtype=torch.float32),
            )
        return loss

    def _update_policy(
        self, buffer: PPOTransitionBuffer, reporter: BatchProgressReporter | None = None
    ) -> dict[str, float]:
        """只更新 Router/CCM/Critic；PPO transition 仍保留原始采样动作。"""
        if self.agent is None or self.optimizer is None:
            raise RuntimeError("TierPPOWorkflow is not initialized")
        full_batch = buffer.as_minibatch()
        advantages, returns = compute_gae(full_batch.reward, full_batch.value, full_batch.done)
        history: list[dict[str, float]] = []
        self.agent.train()
        for step, (indices, minibatch) in enumerate(buffer.iter_indexed_minibatches(
            self.config.tier_ppo.batch_config().ppo_minibatch_size,
            shuffle=True,
        ), start=1):
            batch_started_at, data_time = reporter.begin_batch() if reporter else (0.0, 0.0)
            if minibatch.critic_context is None:
                raise ValueError("TierPPO requires one catalog context per transition")
            output = self.agent.evaluate_actions(
                minibatch.state.to(self.device, dtype=torch.float32),
                minibatch.raw_action.to(self.device),
                catalog_context=minibatch.critic_context.to(self.device, dtype=torch.float32),
                complexity_input=(
                    minibatch.complexity_input.to(self.device, dtype=torch.float32)
                    if minibatch.complexity_input is not None
                    else None
                ),
                complexity_spatial_shapes=minibatch.complexity_spatial_shapes,
            )
            losses = ppo_clipped_actor_critic_loss(
                new_log_prob=output.log_prob,
                old_log_prob=minibatch.old_log_prob.to(self.device),
                advantages=advantages[indices].to(self.device),
                returns=returns[indices].to(self.device),
                values=output.value,
                entropy=output.entropy,
                entropy_coef=self.config.tier_ppo.entropy_coef,
            )
            complexity_loss = self._complexity_loss(output.complexity_output, minibatch)
            collapse_penalty = _tier_collapse_penalty(
                output.logits,
                self.config.tier_ppo.collapse_penalty_coef,
            )
            total_loss = (
                losses["loss"]
                + self.config.tier_ppo.complexity_loss_coef * complexity_loss
                + collapse_penalty
            )
            self.optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(self.agent.parameters(), max_norm=1.0)
            self.optimizer.step()
            if reporter:
                reporter.finish_batch(
                    step=step,
                    started_at=batch_started_at,
                    data_time=data_time,
                    losses={
                        "total": total_loss,
                        "ppo": losses["loss"],
                        "complexity": complexity_loss,
                        "collapse": collapse_penalty,
                    },
                    optimizer={
                        "learning_rate": self.optimizer.param_groups[0]["lr"],
                        "gradient_norm": gradient_norm,
                    },
                    extra={"phase": "policy-update"},
                )
            history.append(
                {
                    "loss": float(total_loss.detach().item()),
                    "ppo_loss": float(losses["loss"].detach().item()),
                    "complexity_loss": float(complexity_loss.detach().item()),
                    "collapse_penalty": float(collapse_penalty.detach().item()),
                    "gradient_norm": float(gradient_norm.detach().item()),
                }
            )
        count = max(1, len(history))
        return {
            "loss_mean": sum(item["loss"] for item in history) / count,
            "ppo_loss_mean": sum(item["ppo_loss"] for item in history) / count,
            "complexity_loss_mean": sum(item["complexity_loss"] for item in history) / count,
            "collapse_penalty": sum(item["collapse_penalty"] for item in history) / count,
            "gradient_norm": history[-1]["gradient_norm"],
            "gradient_norm_mean": sum(item["gradient_norm"] for item in history) / count,
        }

    def _assert_invariants(self) -> None:
        if self.agent is None or self._frozen_detector_hash is None:
            raise RuntimeError("TierPPOWorkflow is not initialized")
        if _frozen_parameter_hash(self._frozen_detector_parameters) != self._frozen_detector_hash:
            raise RuntimeError("frozen detector parameters changed during TierPPO")
        if any(parameter.requires_grad for _, parameter in self._frozen_detector_parameters):
            raise RuntimeError("detector parameters must remain frozen during TierPPO")
        if any(parameter.dtype != torch.float32 for parameter in self.agent.parameters()):
            raise RuntimeError("TierPPO trainable parameters must remain float32")
        if self.agent.router.actor.out_features != TIER_COUNT:
            raise RuntimeError("TierRouter actor output width changed")

    def _ccm_config(self) -> dict[str, object]:
        tier = self.config.tier_ppo
        if self.agent is None:
            raise RuntimeError("TierPPOWorkflow is not initialized")
        return {
            "variant": tier.ccm_variant,
            "hidden_channels": tier.ccm_hidden_channels,
            "complexity_input_source": tier.complexity_input_source,
            "use_ccm": tier.use_ccm,
            "use_state_spatial_encoder": tier.use_state_spatial_encoder,
            "complexity_bypass_threshold": tier.complexity_bypass_threshold,
            "feature_dim": self.agent.router.feature_dim,
            "router_hidden_dim": self.agent.router.hidden_dim,
            "margin_threshold": tier.margin_threshold,
            "routing_overhead_ms": tier.routing_overhead_ms,
        }

    def run(self) -> dict[str, Any]:
        """执行多个 PPO epoch，并保存训练候选而非论文最终模型。"""
        self.initialize()
        if self.agent is None or self.optimizer is None or self.detector is None:
            raise RuntimeError("TierPPOWorkflow initialization failed")
        rng = random.Random(int(self.config.runtime.seed))
        output_dir = log_dir(self.config)
        seen_catalog_hashes = {catalog.catalog_hash for catalog in self.catalogs}
        best_training_reward = float("-inf")
        training_best_router_path: Path | None = None
        latest_checkpoint_path: Path | None = None
        final_metrics: dict[str, object] = {}
        try:
            for epoch in range(1, self.config.tier_ppo.epochs + 1):
                reporter = BatchProgressReporter(
                    "TierPPO", print_freq=self.config.runtime.print_freq, device=self.device
                )
                reporter.start_epoch(epoch, self.config.tier_ppo.epochs, self.config.tier_ppo.rollout_steps)
                buffer, rollout_metrics = self._collect_rollout(rng, reporter)
                update_reporter = BatchProgressReporter(
                    "TierPPO-update", print_freq=self.config.runtime.print_freq, device=self.device
                )
                update_steps = math.ceil(len(buffer) / self.config.tier_ppo.batch_config().ppo_minibatch_size)
                update_reporter.start_epoch(epoch, self.config.tier_ppo.epochs, update_steps)
                update_metrics = self._update_policy(buffer, update_reporter)
                self._assert_invariants()
                metrics = {**rollout_metrics.as_dict(), **update_metrics}
                final_metrics = metrics
                reporter.log_summary(
                    f"TierPPO epoch {epoch}/{self.config.tier_ppo.epochs} summary",
                    {
                        "selected detection total": f"{metrics['selected_detection_total_mean']:.4f}",
                        "selected classification": f"{metrics['selected_classification_loss_mean']:.4f}",
                        "selected bbox": f"{metrics['selected_bbox_loss_mean']:.4f}",
                        "selected GIoU": f"{metrics['selected_giou_loss_mean']:.4f}",
                        "reward mean": f"{metrics['reward_mean']:.4f}",
                        "PPO loss mean": f"{metrics['ppo_loss_mean']:.4f}",
                        "gradient norm": f"{metrics['gradient_norm']:.4f}",
                        "tier distribution": metrics["tier_distribution"],
                        "pair distribution": metrics["pair_distribution"],
                    },
                )
                checkpoint = build_training_checkpoint(
                    epoch=epoch,
                    model_size=self.config.model.size,
                    detector_artifact_hash=self.catalogs[0].metadata.detector_artifact_hash,
                    ccm_config=self._ccm_config(),
                    router_state=self.agent.router.state_dict(),
                    critic_state=self.agent.critic.state_dict(),
                    optimizer_state=self.optimizer.state_dict(),
                    seen_catalog_hashes=sorted(seen_catalog_hashes),
                    metrics=metrics,
                )
                latest_checkpoint_path = save_checkpoint_artifact(
                    output_dir / "tier_ppo_latest.pth", self.config, checkpoint
                )
                # 每个 epoch 同时落一份可部署 Router，供周期性确定性评估选优。
                save_router_artifact(
                    output_dir / "routers" / f"tier_router_epoch_{epoch}.pt",
                    build_router_artifact(
                        model_size=self.config.model.size,
                        detector_artifact_hash=self.catalogs[0].metadata.detector_artifact_hash,
                        ccm_config=self._ccm_config(),
                        router_state=self.agent.router.state_dict(),
                        seen_catalog_hashes=sorted(seen_catalog_hashes),
                    ),
                )
                # Catalog reward selects a training checkpoint only. Publication
                # selection requires the separate deterministic COCO evaluation.
                epoch_score = float(metrics["reward_mean"])
                if epoch_score >= best_training_reward:
                    best_training_reward = epoch_score
                    router = build_router_artifact(
                        model_size=self.config.model.size,
                        detector_artifact_hash=self.catalogs[0].metadata.detector_artifact_hash,
                        ccm_config=self._ccm_config(),
                        router_state=self.agent.router.state_dict(),
                        seen_catalog_hashes=sorted(seen_catalog_hashes),
                    )
                    training_best_router_path = save_router_artifact(
                        output_dir / "tier_router_training_best.pt", router
                    )
                write_train_log(
                    self.config,
                    {
                        "mode": "tier_ppo",
                        "epoch": epoch,
                        "training_precision": "fp32",
                        **metrics,
                    },
                )
        finally:
            # Router state is persisted independently. Detaching it prevents an
            # accidental detector checkpoint from silently embedding PPO modules.
            self.detector.set_pair_controller(None)
        self.trainable_parameters_changed = any(
            not torch.equal(self._initial_trainable_state[name], value)
            for name, value in self.agent.state_dict().items()
        )
        if training_best_router_path is None or latest_checkpoint_path is None:
            raise RuntimeError("TierPPO did not produce training artifacts")
        report: dict[str, Any] = {
            "status": "completed",
            "mode": "tier_ppo",
            "training_precision": "fp32",
            "detector_artifact_hash": self.catalogs[0].metadata.detector_artifact_hash,
            "catalog_hashes": sorted(seen_catalog_hashes),
            "latest_checkpoint": str(latest_checkpoint_path),
            "training_best_router_artifact": str(training_best_router_path),
            "best_training_catalog_reward": best_training_reward,
            **final_metrics,
        }
        write_final_report(self.config, report)
        return report


def run_tier_ppo(
    config: TrainConfig,
    *,
    catalog_loader: Callable[[Path], ActionCatalog] = load_action_catalog,
    model_builder: Callable[..., Any] | None = None,
    data_loader_builder: Callable[..., Iterable[tuple[Any, Sequence[Mapping[str, Any]]]]] = build_train_loader,
    criterion_builder: Callable[..., Any] = build_criterion,
) -> dict[str, Any]:
    """正式 TierPPO 入口；默认从模型规格构建 RF-DETR wrapper。"""
    if model_builder is None:
        from RLUpdate.src.modeling import build_model_wrapper

        model_builder = build_model_wrapper
    return TierPPOWorkflow(
        config=config,
        catalog_loader=catalog_loader,
        model_builder=model_builder,
        data_loader_builder=data_loader_builder,
        criterion_builder=criterion_builder,
    ).run()


__all__ = ["TierPPOWorkflow", "build_criterion", "build_train_loader", "run_tier_ppo"]
