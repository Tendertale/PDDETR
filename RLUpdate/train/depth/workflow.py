# ------------------------------------------------------------------------

# ------------------------------------------------------------------------

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import replace
import itertools
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Mapping

import torch
import torch.nn.functional as F
from RLUpdate.src.agents import IndependentDepthPPOAgent
from RLUpdate.src.agents import IndependentRLController
from RLUpdate.src.LightCCM import build_light_ccm
from RLUpdate.src.complexity import (
    ComplexityBuckets,
    CountingComplexityModule,
    build_count_bucket_targets,
    compute_ccm_aux_targets,
)
from RLUpdate.src.ppo import compute_gae, ppo_clipped_actor_critic_loss
from RLUpdate.src.reward import (
    compute_action_distribution_collapse_penalty,
    compute_batch_detection_proxy,
    compute_image_complexity_from_targets,
    compute_ppo_rewards,
)
from RLUpdate.src.rollout import PPOTransition, PPOTransitionBuffer
from RLUpdate.train.config import log_dir
from RLUpdate.train.config import save_best_checkpoint
from RLUpdate.train.config import save_best_latency_checkpoint
from RLUpdate.train.config import save_latest_checkpoint
from RLUpdate.train.config import with_artifact_provenance
from RLUpdate.train.config import write_cycle_report
from RLUpdate.train.config import write_eval_summary
from RLUpdate.train.config import write_final_report
from RLUpdate.train.config import write_train_log
from RLUpdate.train.config import parse_latency_profile_file
from RLUpdate.train.det.adapter import run_detector_adapt
from RLUpdate.train.det.runtime import build_rl_optimizer
from RLUpdate.train.det.runtime import evaluate_policy_checkpoint
from RLUpdate.src.eval import run_latency_eval
from rfdetr.util.logger import get_logger

if TYPE_CHECKING:
    from RLUpdate.train.config import TrainConfig

logger = get_logger()
COMPLEXITY_BUCKETS = ComplexityBuckets()

# ── COCO eval cache (built once per run_depth_ppo call) ──
_coco_eval_cache: dict[str, Any] = {}


def get_or_build_coco_eval_suite(
    dataset_dir: str,
    model_size: str,
    device: torch.device,
    pretrain_weights: str,
) -> dict[str, Any]:
    """Build (or retrieve cached) COCO val loader + criterion + postprocessors."""
    cache_key = f"{dataset_dir}:{model_size}:{str(device)}"
    if cache_key in _coco_eval_cache:
        return _coco_eval_cache[cache_key]

    from torch.utils.data import DataLoader, SequentialSampler

    from RLUpdate.src.modeling import build_model_wrapper
    from rfdetr.datasets import build_dataset, get_coco_api_from_dataset
    from rfdetr.models import build_criterion_and_postprocessors
    from rfdetr.util import misc as utils

    wrapper = build_model_wrapper(model_size, num_classes=90, pretrain_weights=pretrain_weights, device=str(device))
    model_args = wrapper.model.args
    model_args.dataset_file = "coco"
    model_args.dataset_dir = str(dataset_dir)
    model_args.coco_path = str(dataset_dir)
    model_args.device = str(device)
    model_args.batch_size = 1
    model_args.num_workers = 2
    model_args.square_resize_div_64 = True
    model_args.eval_max_dets = 100
    model_args.fp16_eval = False
    model_args.print_freq = 20  # suppress per-batch logging
    model_args.progress_bar = False

    dataset_val = build_dataset(image_set="val", args=model_args, resolution=wrapper.model.resolution)
    sampler_val = SequentialSampler(dataset_val)
    val_loader = DataLoader(
        dataset_val, batch_size=1, sampler=sampler_val,
        drop_last=False, collate_fn=utils.collate_fn, num_workers=2,
    )
    base_ds = get_coco_api_from_dataset(dataset_val)
    criterion, postprocess = build_criterion_and_postprocessors(model_args)

    suite = {
        "wrapper": wrapper,
        "val_loader": val_loader,
        "base_ds": base_ds,
        "criterion": criterion,
        "postprocess": postprocess,
        "model_args": model_args,
    }
    _coco_eval_cache[cache_key] = suite
    return suite


def run_epoch_mAP_eval(
    model: torch.nn.Module,
    eval_suite: dict[str, Any],
    device: torch.device,
    max_images: int | None = None,
    header_suffix: str = "",
) -> dict[str, float]:
    """Run COCO mAP eval on val set, or on a bounded subset when `max_images` is set.

    2026-05-19: eval uses sampled RL actions so the metric reflects policy
    distribution instead of collapsing to greedy argmax on eval().
    """
    from torch.utils.data import DataLoader, Subset

    from rfdetr.engine import evaluate
    from rfdetr.util import misc as utils

    criterion = eval_suite["criterion"].to(device)
    criterion.eval()
    model.eval()

    # Build subset loader with known __len__ (required by evaluate's MetricLogger)
    full_dataset = eval_suite["val_loader"].dataset
    if max_images is None:
        subset_loader = eval_suite["val_loader"]
    else:
        num_samples = min(int(max_images), len(full_dataset))
        subset = Subset(full_dataset, range(num_samples))
        subset_loader = DataLoader(
            subset, batch_size=1, shuffle=False,
            drop_last=False, collate_fn=utils.collate_fn, num_workers=0,
        )

    stats, _ = evaluate(
        model, criterion, eval_suite["postprocess"],
        subset_loader, eval_suite["base_ds"], device,
        eval_suite["model_args"], header=f"EpochEval{header_suffix}",
    )

    coco_eval_bbox = stats.get("coco_eval_bbox", [])
    return {
        "map_50": float(coco_eval_bbox[1]) if len(coco_eval_bbox) > 1 else float("nan"),
        "map_50_95": float(coco_eval_bbox[0]) if len(coco_eval_bbox) > 0 else float("nan"),
    }


def _compute_ccm_aux_target(targets: list[dict[str, object]]) -> torch.Tensor:
    """Compute CCM aux regression target [eff_count, small_ratio, medium_ratio] from GT.

    2026-05-20: wraps shared CCM aux_target helper so depth and mix PPO
    rollouts use identical target semantics without needing a CCM instance.
    """
    aux_targets = compute_ccm_aux_targets(targets)
    if aux_targets is None or aux_targets.numel() == 0:
        return torch.zeros(3, dtype=torch.float32)
    return aux_targets[0]


def _reset_actor_weights_and_optimizer(agent: IndependentDepthPPOAgent, optimizer) -> None:
    """Reinitialize actor weights and clear corresponding optimizer state.

    Preserves StateEncoder, Critic, and CCM — only the Actor (policy head)
    is reset.  Used when policy has collapsed to a single action for N
    consecutive epochs (2026-05-14).
    """
    agent.actor.apply(agent._init_weights)
    actor_param_ids = {id(p) for p in agent.actor.parameters()}
    state_keys = list(optimizer.state.keys())
    for param in state_keys:
        if id(param) in actor_param_ids:
            state = optimizer.state[param]
            if "exp_avg" in state:
                state["exp_avg"].zero_()
            if "exp_avg_sq" in state:
                state["exp_avg_sq"].zero_()
            if "step" in state and isinstance(state["step"], (int, float)):
                state["step"] = 0


@dataclass(frozen=True)
class RolloutResult:
    """保存一次 rollout 的缓存和统计信息。"""

    buffer: PPOTransitionBuffer
    metrics: Mapping[str, float]


@dataclass(frozen=True)
class DepthEpochResult:
    """保存一次 PPO epoch 的中间产物。"""

    event: dict[str, float | int | str]
    checkpoint_payload: dict[str, Any]
    checkpoint_path: str
    eval_summary_path: str
    best_checkpoint_path: str | None


def move_targets_to_device(targets, device: torch.device) -> list[dict[str, object]]:
    """把标注字典中的张量搬到目标设备。"""
    moved_targets = []
    for target in targets:
        moved_targets.append(
            {
                key: value.to(device) if torch.is_tensor(value) else value
                for key, value in target.items()
            }
        )
    return moved_targets


def target_complexity_bucket(targets: list[dict[str, object]], device: torch.device) -> torch.Tensor:
    """根据标注目标数量生成复杂度 bucket 监督标签。"""
    label_counts = torch.tensor(
        [int(target.get("labels", torch.empty(0)).shape[0]) for target in targets],
        dtype=torch.long,
        device=device,
    )
    return build_count_bucket_targets(label_counts, COMPLEXITY_BUCKETS)


def normalize_complexity_bucket(bucket_ids: torch.Tensor) -> torch.Tensor:
    """把复杂度 bucket 映射到 [0, 1] 分数。"""
    return bucket_ids.reshape(-1).to(dtype=torch.float32) / max(1, COMPLEXITY_BUCKETS.num_buckets - 1)


def build_latency_profile(config: "TrainConfig") -> tuple[dict[tuple[int, int], float], float] | None:
    """构建 (depth, query) 组合到真实延迟的映射。

    由 --enable-latency-reward 控制是否加载。
    JSON 格式: {"1_52": 6.2, "1_128": 6.8, "2_300": 8.5, ...}
    key 格式为 "depth_query"，value 为 wall-clock ms（含 controller 开销）。
    2026-05-20: 返回的 latency_map 会进入 depth PPO reward，而不只作为诊断。

    返回 (latency_map, baseline_latency_ms)：
    - latency_map: {(depth, query) -> latency_ms}
    - baseline_latency_ms: 所有测量组合中的最大延迟值
    若 JSON 不存在或 enable_latency_reward=False，返回 None。
    """
    latency_map = parse_latency_profile_file(config.depth.latency_profile_json)
    if not latency_map:
        return None
    baseline = max(latency_map.values())
    return latency_map, float(baseline)


def collect_depth_rollout(
    config: "TrainConfig",
    agent: IndependentDepthPPOAgent,
) -> RolloutResult:
    """采集 depth PPO 训练所需的一批 transition。

    depth-only 模式下 query budget 固定为 detector 默认值（num_queries=300），
    不通过 CCM bucket 隐式注入复杂度感知的 query 调度。
    CCM 的 complexity score/bucket 仅用于 complexity_alignment reward，
    不参与 query budget 决策。
    """
    from torch.utils.data import DataLoader, SequentialSampler

    from RLUpdate.src.modeling import build_model_wrapper
    from rfdetr.datasets import build_dataset
    from rfdetr.util import misc as utils

    device = torch.device(config.runtime.device)
    wrapper = build_model_wrapper(
        config.model.size,
        num_classes=90,
        pretrain_weights=config.model.base_detector_pth,
        device=str(device),
        dec_layers=config.model.dec_layers,
    )
    model_args = wrapper.model.args
    model_args.dataset_file = config.dataset.file
    model_args.dataset_dir = str(config.dataset.dir)
    model_args.coco_path = str(config.dataset.dir)
    model_args.device = str(device)
    model_args.batch_size = 1
    model_args.num_workers = config.runtime.num_workers
    model_args.square_resize_div_64 = True
    dataset = build_dataset(image_set="train", args=model_args, resolution=wrapper.model.resolution)
    loader = DataLoader(
        dataset,
        batch_size=1,
        sampler=SequentialSampler(dataset),
        drop_last=False,
        collate_fn=utils.collate_fn,
        num_workers=config.runtime.num_workers,
    )

    model = wrapper.model.model.to(device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    controller = IndependentRLController(
        depth_agent=agent,
        query_agent=None,
        complexity_query_budgets=None,
    ).to(device)
    model.set_rl_agent(controller)
    model.train()
    agent.train()

    latency_profile_raw = build_latency_profile(config) if config.depth.enable_latency_reward else None
    if config.depth.enable_latency_reward and latency_profile_raw is None:
        raise ValueError(
            "depth PPO real-latency reward requires a valid latency_profile_json generated by RLUpdate.src.calibrate"
        )
    latency_map = latency_profile_raw[0] if latency_profile_raw else None
    latency_reference_ms = latency_profile_raw[1] if latency_profile_raw else None
    batch_config = config.depth.batch_config()
    buffer = PPOTransitionBuffer()
    reward_values: list[float] = []
    layer_values: list[float] = []
    query_values: list[float] = []
    complexity_values: list[float] = []
    accuracy_proxy_values: list[float] = []
    complexity_target_values: list[float] = []
    all_executed_layers: list[int] = []

    for samples, targets in itertools.islice(itertools.cycle(loader), batch_config.rollout_steps_per_update):
        samples = samples.to(device)
        moved_targets = move_targets_to_device(targets, device)
        outputs = model(samples, targets=moved_targets)
        rl_meta = outputs.get("rl_meta")
        if not rl_meta:
            raise ValueError("Depth rollout requires rl_meta in detector outputs")
        executed_layers = rl_meta["executed_layers"].reshape(-1)
        action_dict = rl_meta["action_dict"]
        executed_query_budget = action_dict.get("num_queries")
        if executed_query_budget is None:
            executed_query_budget = rl_meta.get("executed_queries")
        if executed_query_budget is None and latency_map is not None:
            executed_query_budget = torch.full_like(executed_layers, int(config.model.num_queries), dtype=torch.long)
        raw_action = action_dict["raw_depth_action"].reshape(-1)
        depth_log_prob = rl_meta["log_prob"]["depth"].reshape(-1)
        depth_value = rl_meta["value"]["depth"].reshape(-1)
        complexity_target = target_complexity_bucket(moved_targets, device=device)
        # v9 (2026-05-19): GT complexity oracle uses 7:2:1 + three factors; CCM learns it via aux_loss.
        complexity_score = compute_image_complexity_from_targets(moved_targets).to(device)
        # v10 (2026-05-28): per-step accuracy penalty from detection quality proxy
        accuracy_proxy = compute_batch_detection_proxy(outputs, moved_targets)
        # Speed + complexity-alignment + accuracy-penalty reward.
        # Collapse penalty applied at buffer level via compute_action_distribution_collapse_penalty.
        reward = compute_ppo_rewards(
            actions=executed_layers,
            executed_depth=executed_layers.to(dtype=torch.float32),
            max_depth=config.model.dec_layers,
            min_depth=min(config.depth.candidates),
            speed_coef=config.depth.speed_coef,
            complexity_score=complexity_score,
            complexity_coef=config.depth.complexity_coef,
            executed_query=executed_query_budget,
            latency_map=latency_map,
            accuracy_proxy=accuracy_proxy,
            accuracy_coef=config.depth.accuracy_coef * 2,  # 2x amplification
        )
        # CCM aux_target: [eff_count, small_ratio, medium_ratio], stored w/o grad.
        # Used in run_depth_epoch alongside the single CCM forward from
        # evaluate_actions to compute aux_loss (one graph, no inplace conflict).
        _aux_target = _compute_ccm_aux_target(moved_targets)
        complexity_input = rl_meta.get("complexity_input")
        for index in range(executed_layers.numel()):
            buffer.add(
                PPOTransition(
                    state=rl_meta["state_feature"][index],
                    complexity_input=complexity_input[index] if complexity_input is not None else None,
                    complexity_spatial_shapes=rl_meta["complexity_spatial_shapes"],
                    raw_action=raw_action[index],
                    action=executed_layers[index],
                    old_log_prob=depth_log_prob[index].detach(),
                    value=depth_value[index].detach(),
                    reward=reward[index].detach(),
                    done=torch.tensor(index == executed_layers.numel() - 1, device=device),
                    complexity_score=complexity_score[index],
                    complexity_target=complexity_target[index],
                    aux_target=_aux_target,
                )
            )
        reward_values.extend(float(value) for value in reward.detach().cpu().tolist())
        layer_values.extend(float(value) for value in executed_layers.detach().cpu().tolist())
        all_executed_layers.extend(int(value) for value in executed_layers.detach().cpu().tolist())
        if executed_query_budget is not None:
            query_values.extend(float(value) for value in executed_query_budget.reshape(-1).detach().cpu().tolist())
        complexity_values.extend(float(value) for value in complexity_score.detach().cpu().tolist())
        accuracy_proxy_values.append(float(accuracy_proxy.item()))
        complexity_target_values.extend(
            float(value) for value in normalize_complexity_bucket(complexity_target).detach().cpu().tolist()
        )

    count = max(1, len(reward_values))
    return RolloutResult(
        buffer=buffer,
        metrics={
            "reward_mean": sum(reward_values) / count,
            "mean_executed_layers": sum(layer_values) / count,
            "mean_executed_queries": (sum(query_values) / max(1, len(query_values))) if query_values else 0.0,
            "complexity_score_mean": sum(complexity_values) / count, #todo:该指标在metric下会变成0
            "complexity_target_mean": sum(complexity_target_values) / max(1, len(complexity_target_values)),
            "accuracy_proxy_mean": sum(accuracy_proxy_values) / max(1, len(accuracy_proxy_values)),
            "speed_reward_enabled": 1.0,  # speed term always on; latency_reference_ms marks real-latency mode
            "num_unique_actions": len(set(all_executed_layers)),
            "latency_reference_ms": latency_reference_ms,  # diagnostic from calibration table
        },
    )


def build_depth_agent(config: "TrainConfig") -> IndependentDepthPPOAgent:
    """按模型尺寸构建 depth PPO agent。"""
    from RLUpdate.src.action_spaces import DecoderDepthActionSpace
    from RLUpdate.src.modeling import get_model_spec

    detector_hidden_dim = int(get_model_spec(config.model.size).config_cls()().hidden_dim)
    agent_hidden_dim = max(128, detector_hidden_dim // 2)
    action_space = DecoderDepthActionSpace(
        dec_layers=config.model.dec_layers,
        candidates=config.depth.candidates,
    )
    ccm_hidden_channels = config.depth.ccm_hidden_channels
    if ccm_hidden_channels is not None and int(ccm_hidden_channels) <= 0:
        raise ValueError(f"ccm_hidden_channels must be > 0, got {ccm_hidden_channels}")
    if not config.depth.use_ccm:
        complexity_module = None
    elif config.depth.ccm_variant == "baseline":
        complexity_module = CountingComplexityModule(
            in_channels=detector_hidden_dim,
            hidden_channels=int(ccm_hidden_channels) if ccm_hidden_channels is not None else max(64, agent_hidden_dim),
            num_buckets=COMPLEXITY_BUCKETS.num_buckets,
        )
    else:
        default_hidden_by_variant = {
            "token_pool": 128,
            "light_conv": 64,
            "slim_dilated": 256,
        }
        complexity_module = build_light_ccm(
            config.depth.ccm_variant,
            in_channels=detector_hidden_dim,
            hidden_channels=(
                int(ccm_hidden_channels)
                if ccm_hidden_channels is not None
                else default_hidden_by_variant[config.depth.ccm_variant]
            ),
            num_buckets=COMPLEXITY_BUCKETS.num_buckets,
        )
    return IndependentDepthPPOAgent(
        feature_dim=detector_hidden_dim,
        hidden_dim=agent_hidden_dim,
        action_space=action_space,
        complexity_module=complexity_module,
        complexity_bypass_threshold=config.depth.complexity_bypass_threshold,
        complexity_input_source=config.depth.complexity_input_source,
        use_state_spatial_encoder=config.depth.use_state_spatial_encoder,
    )


def build_depth_checkpoint_payload(
    config: "TrainConfig",
    agent: IndependentDepthPPOAgent,
    epoch: int,
    rollout: RolloutResult,
) -> dict[str, Any]:
    """整理 depth PPO 的 checkpoint 内容。

    2026-05-07: depth checkpoint 仅保存 depth agent 状态，不再序列化 depth-only
    场景下的隐式 query budget 映射。
    """
    return {
        "mode": "depth_ppo",
        "epoch": epoch,
        "model_size": config.model.size,
        "depth_candidates": list(config.depth.candidates),
        "ccm_variant": config.depth.ccm_variant,
        "ccm_hidden_channels": config.depth.ccm_hidden_channels,
        "complexity_input_source": config.depth.complexity_input_source,
        "use_ccm": config.depth.use_ccm,
        "use_state_spatial_encoder": config.depth.use_state_spatial_encoder,
        "depth_agent": agent.state_dict(),
        "complexity_num_buckets": int(COMPLEXITY_BUCKETS.num_buckets),
        "metrics": dict(rollout.metrics),
    }


def run_depth_epoch(
    config: "TrainConfig",
    *,
    epoch: int,
    agent: IndependentDepthPPOAgent,
    optimizer,
    best_reward_mean: float | None,
    collect: Callable[["TrainConfig", IndependentDepthPPOAgent], RolloutResult],
    entropy_coef_override: float | None = None,
) -> DepthEpochResult:
    """执行一次完整的 depth PPO 更新。"""
    rollout = collect(config, agent)
    full_batch = rollout.buffer.as_minibatch()
    collapse_penalty = compute_action_distribution_collapse_penalty(
        actions=full_batch.action,
        action_candidates=config.depth.candidates,
        penalty_coef=config.depth.collapse_penalty_coef,
    )
    adjusted_rewards = full_batch.reward - collapse_penalty
    advantages, returns = compute_gae(
        rewards=adjusted_rewards,
        values=full_batch.value,
        dones=full_batch.done,
    )

    loss_history: list[dict[str, float]] = []
    for indices, minibatch in rollout.buffer.iter_indexed_minibatches(
        config.depth.batch_config().ppo_minibatch_size,
        shuffle=True,
    ):
        # ── Single CCM forward: pre-compute embedding if aux_target available ──
        complexity_loss = torch.zeros((), dtype=torch.float32, device=config.runtime.device)
        ccm_embedding = None
        if minibatch.aux_target is not None and agent.complexity_module is not None:
            ccm_out = agent.infer_complexity_from_input(
                minibatch.state,
                complexity_input=minibatch.complexity_input,
                complexity_spatial_shapes=minibatch.complexity_spatial_shapes,
            )
            if ccm_out is not None:
                ccm_embedding = ccm_out.embedding
                aux_target = minibatch.aux_target.to(device=ccm_embedding.device)
                aux_pred = agent.complexity_module.aux_head(ccm_embedding)
                complexity_loss = F.mse_loss(aux_pred, aux_target, reduction="none").mean() * 0.01
                # complexity_head: directly predict GT complexity from detached embedding
                if minibatch.complexity_score is not None:
                    gt_complexity = minibatch.complexity_score.to(device=ccm_embedding.device)
                    complexity_pred = agent.complexity_module.complexity_head(ccm_embedding.detach())
                    complexity_loss = complexity_loss + F.mse_loss(
                        complexity_pred.squeeze(-1), gt_complexity,
                    ) * 0.1

        new_log_prob, values, entropy = agent.evaluate_actions(
            minibatch.state,
            minibatch.raw_action,
            complexity_input=minibatch.complexity_input,
            complexity_spatial_shapes=minibatch.complexity_spatial_shapes,
            complexity_features=ccm_embedding,
        )
        losses = ppo_clipped_actor_critic_loss(
            new_log_prob=new_log_prob,
            old_log_prob=minibatch.old_log_prob,
            advantages=advantages[indices],
            returns=returns[indices],
            values=values,
            entropy=entropy,
            entropy_coef=entropy_coef_override if entropy_coef_override is not None else float(config.depth.entropy_coef),
        )
        total_loss = losses["loss"] + float(config.depth.complexity_loss_coef) * complexity_loss
        optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(agent.parameters(), max_norm=1.0)
        optimizer.step()
        loss_history.append(
            {
                "loss": float(total_loss.detach().item()),
                "ppo_loss": float(losses["loss"].detach().item()),
                "policy_loss": float(losses["policy_loss"].detach().item()),
                "value_loss": float(losses["value_loss"].detach().item()),
                "entropy_loss": float(losses["entropy_loss"].detach().item()),
                "approx_kl": float(losses["approx_kl"].detach().item()),
                "clip_fraction": float(losses["clip_fraction"].detach().item()),
                "complexity_loss": float(complexity_loss.detach().item()),
            }
        )

    mean_loss = sum(item["loss"] for item in loss_history) / max(1, len(loss_history))
    mean_complexity_loss = sum(item["complexity_loss"] for item in loss_history) / max(1, len(loss_history))
    mean_reward = float(adjusted_rewards.mean().item())
    checkpoint_payload = build_depth_checkpoint_payload(config, agent, epoch, rollout)
    latest_checkpoint_path = save_latest_checkpoint(config, "depth", checkpoint_payload)
    event = {
        "mode": "depth_ppo",
        "epoch": epoch,
        "update": epoch,
        "loss_mean": mean_loss,
        "complexity_loss_mean": mean_complexity_loss,
        "reward_mean": mean_reward,
        "collapse_penalty": float(collapse_penalty.item()),
        **{key: float(value) for key, value in rollout.metrics.items() if value is not None},
    }
    write_train_log(config, event)
    eval_summary = evaluate_policy_checkpoint(event)
    eval_summary["checkpoint"] = str(latest_checkpoint_path)
    eval_summary_path = write_eval_summary(config, eval_summary)

    best_checkpoint_path = None
    if eval_summary["passed"] and (best_reward_mean is None or mean_reward >= best_reward_mean):
        best_checkpoint_path = str(save_best_checkpoint(config, "depth", checkpoint_payload))
    return DepthEpochResult(
        event=event,
        checkpoint_payload=checkpoint_payload,
        checkpoint_path=str(latest_checkpoint_path),
        eval_summary_path=str(eval_summary_path),
        best_checkpoint_path=best_checkpoint_path,
    )


def build_depth_final_report(
    config: "TrainConfig",
    epoch_result: DepthEpochResult,
    best_checkpoint_path: str | None,
    best_latency_checkpoint_path: str | None,
    best_map50_record: dict[str, Any] | None,
    best_latency_record: dict[str, Any] | None,
    baseline_reference: dict[str, Any] | None,
) -> dict[str, Any]:
    """整理 depth PPO 最终输出报告。"""
    event = epoch_result.event
    return with_artifact_provenance(config, {
        "status": "completed",
        "mode": "depth_ppo",
        "updates": int(config.depth.epochs),
        "output_dir": str(config.runtime.output_dir),
        "checkpoint": epoch_result.checkpoint_path,
        "best_checkpoint": best_checkpoint_path,
        "best_latency_checkpoint": best_latency_checkpoint_path,
        "eval_summary": epoch_result.eval_summary_path,
        "baseline_reference": baseline_reference,
        "reward_mean": float(event["reward_mean"]),
        "collapse_penalty": float(event["collapse_penalty"]),
        "loss_mean": float(event["loss_mean"]),
        "complexity_loss_mean": float(event.get("complexity_loss_mean", 0.0)),
        "best_map50_record": best_map50_record,
        "best_latency_record": best_latency_record,
        "collector_metrics": {
            key: float(value)
            for key, value in event.items()
            if key in {
                "reward_mean",
                "mean_executed_layers",
                "mean_executed_queries",
                "complexity_score_mean",
                "complexity_target_mean",
                "speed_reward_enabled",
                "latency_reference_ms",
            }
        },
    })


def run_depth_ppo(
    config: "TrainConfig",
    *,
    agent: IndependentDepthPPOAgent | None = None,
    collect: Callable[["TrainConfig", IndependentDepthPPOAgent], RolloutResult] = collect_depth_rollout,
) -> dict[str, Any]:
    """Speed-only PPO + COCO mAP validation at epoch boundaries (v7).

    Per-step reward = speed only. Accuracy enforced via COCO mAP eval on val
    subset after each epoch. EvalGate uses real mAP instead of proxy.

    塌缩检测: 连续 1 轮 unique_actions==1 → Actor 重置 + exploration window.
    """
    policy = agent or build_depth_agent(config)
    log_dir(config)
    optimizer = build_rl_optimizer(policy.parameters(), lr=config.depth.learning_rate)

    # ── Build COCO eval suite (cached, built once) ──
    eval_suite = get_or_build_coco_eval_suite(
        dataset_dir=str(config.dataset.dir),
        model_size=config.model.size,
        device=torch.device(config.runtime.device),
        pretrain_weights=config.model.base_detector_pth,
    )
    baseline_reference = None
    {
        # 训练开始前先评估一次传入的静态 detector，作为 Stage A 参考基线。
    }
    from RLUpdate.src.modeling import build_model_wrapper
    baseline_wrapper = build_model_wrapper(
        config.model.size,
        num_classes=90,
        pretrain_weights=config.model.base_detector_pth,
        device=str(config.runtime.device),
    )
    baseline_model = baseline_wrapper.model.model.to(torch.device(config.runtime.device))
    baseline_map_metrics = run_epoch_mAP_eval(
        baseline_model,
        eval_suite,
        torch.device(config.runtime.device),
        header_suffix=" [baseline]",
    )
    baseline_latency_metrics = run_latency_eval(
        baseline_model,
        eval_suite["val_loader"],
        torch.device(config.runtime.device),
        dec_layers=int(config.model.dec_layers),
        fallback_layer=int(config.model.dec_layers),
    )
    baseline_reference = {
        "mode": "static_detector_reference",
        "checkpoint": config.model.base_detector_pth,
        "map_50": float(baseline_map_metrics["map_50"]),
        "map_50_95": float(baseline_map_metrics["map_50_95"]),
        "eval_latency_ms": float(baseline_latency_metrics["eval_latency_ms"]),
        "latency_ms_mean": float(baseline_latency_metrics["latency_ms_mean"]),
        "latency_ms_p50": float(baseline_latency_metrics["latency_ms_p50"]),
        "latency_ms_p90": float(baseline_latency_metrics["latency_ms_p90"]),
        "latency_ms_p95": float(baseline_latency_metrics["latency_ms_p95"]),
        "fps": float(baseline_latency_metrics["fps"]),
        "action_distribution": baseline_latency_metrics.get("action_distribution", {}),
        "per_action_latency_ms": baseline_latency_metrics.get("per_action_latency_ms", {}),
    }
    print(
        "[depth_ppo] Baseline  map@50=%.4f  map@50:95=%.4f  latency=%.4fms  fps=%.2f"
        % (
            float(baseline_reference["map_50"]),
            float(baseline_reference["map_50_95"]),
            float(baseline_reference["eval_latency_ms"]),
            float(baseline_reference["fps"]),
        ),
        flush=True,
    )
    logger.info(
        "%s baseline map@50=%.4f mAP@50:95=%.4f latency=%.4fms fps=%.2f",
        "depth_ppo",
        float(baseline_reference["map_50"]),
        float(baseline_reference["map_50_95"]),
        float(baseline_reference["eval_latency_ms"]),
        float(baseline_reference["fps"]),
    )
    write_train_log(config, baseline_reference)

    best_map50 = None
    best_latency_ms = None
    best_checkpoint_path = None
    best_latency_checkpoint_path = None
    best_map50_record = None
    best_latency_record = None
    last_result = None
    consecutive_collapse = 0
    exploration_remaining = 0

    for epoch in range(1, int(config.depth.epochs) + 1):
        print(f"[depth_ppo] Epoch {epoch}/{config.depth.epochs} starting rollout...", flush=True)

        # ── 塌缩检测 ──
        num_unique = int(last_result.event.get("num_unique_actions", 999)) if last_result else 999
        if num_unique == 1:
            consecutive_collapse += 1
        else:
            consecutive_collapse = 0

        if consecutive_collapse >= 1:
            _reset_actor_weights_and_optimizer(policy, optimizer)
            consecutive_collapse = 0
            exploration_remaining = 3
            print(f"[depth_ppo] Epoch {epoch}: actor reset (policy collapsed)", flush=True)
            write_train_log(
                config,
                {
                    "mode": "depth_ppo",
                    "epoch": epoch,
                    "event": "actor_reset",
                    "reason": "policy collapsed to single action for 3 consecutive epochs",
                },
            )

        entropy_override = 0.1 if exploration_remaining > 0 else None
        epoch_result = run_depth_epoch(
            config,
            epoch=epoch,
            agent=policy,
            optimizer=optimizer,
            best_reward_mean=None,  # mAP-based selection replaces reward-based
            collect=collect,
            entropy_coef_override=entropy_override,
        )
        if exploration_remaining > 0:
            exploration_remaining -= 1

        # ── COCO mAP eval on full val set ──
        total_epochs = int(config.depth.epochs)
        model = get_eval_model_from_agent(policy, config)
        map_metrics = run_epoch_mAP_eval(
            model, eval_suite, torch.device(config.runtime.device),
            header_suffix=f" [{epoch}/{total_epochs}]",
        )
        latency_metrics = run_latency_eval(
            model,
            eval_suite["val_loader"],
            torch.device(config.runtime.device),
            dec_layers=int(config.model.dec_layers),
        )
        epoch_map50 = map_metrics["map_50"]
        epoch_result.event["map_50"] = epoch_map50
        epoch_result.event["map_50_95"] = map_metrics["map_50_95"]
        epoch_result.event["eval_latency_ms"] = float(latency_metrics["eval_latency_ms"])
        epoch_result.event["latency_ms_mean"] = float(latency_metrics["latency_ms_mean"])
        epoch_result.event["latency_ms_p50"] = float(latency_metrics["latency_ms_p50"])
        epoch_result.event["latency_ms_p90"] = float(latency_metrics["latency_ms_p90"])
        epoch_result.event["latency_ms_p95"] = float(latency_metrics["latency_ms_p95"])
        epoch_result.event["fps"] = float(latency_metrics["fps"])
        epoch_result.event["action_distribution"] = latency_metrics.get("action_distribution", {})
        epoch_result.event["per_action_latency_ms"] = latency_metrics.get("per_action_latency_ms", {})
        print("[depth_ppo] Epoch %d/%d  depth=%.3f  unique=%d  reward=%.3f  acc_proxy=%.4f  mAP@50=%.4f  mAP@50:95=%.4f  latency=%.4fms  fps=%.2f%s" % (
            epoch, total_epochs,
            float(epoch_result.event.get("mean_executed_layers", 0)),
            int(epoch_result.event.get("num_unique_actions", 0)),
            float(epoch_result.event.get("reward_mean", 0)),
            float(epoch_result.event.get("accuracy_proxy_mean", 0)),
            epoch_map50,
            map_metrics["map_50_95"],
            float(latency_metrics["eval_latency_ms"]),
            float(latency_metrics["fps"]),
            " [explore]" if exploration_remaining + 1 > 0 else "",
        ), flush=True)
        logger.info(
            "%s Epoch %d/%d mAP@50=%.4f mAP@50:95=%.4f latency=%.4fms fps=%.2f",
            "depth_ppo",
            epoch,
            total_epochs,
            epoch_map50,
            map_metrics["map_50_95"],
            float(latency_metrics["eval_latency_ms"]),
            float(latency_metrics["fps"]),
        )
        write_train_log(config, {
            "mode": "depth_ppo",
            "epoch": epoch,
            "event": "coco_eval",
            "map_50": epoch_map50,
            "map_50_95": map_metrics["map_50_95"],
            "eval_latency_ms": float(latency_metrics["eval_latency_ms"]),
            "latency_ms_mean": float(latency_metrics["latency_ms_mean"]),
            "latency_ms_p50": float(latency_metrics["latency_ms_p50"]),
            "latency_ms_p90": float(latency_metrics["latency_ms_p90"]),
            "latency_ms_p95": float(latency_metrics["latency_ms_p95"]),
            "fps": float(latency_metrics["fps"]),
            "action_distribution": latency_metrics.get("action_distribution", {}),
            "per_action_latency_ms": latency_metrics.get("per_action_latency_ms", {}),
        })

        # ── Best checkpoint by mAP@50 ──
        if best_map50 is None or epoch_map50 > best_map50:
            best_map50 = epoch_map50
            checkpoint_payload = epoch_result.checkpoint_payload
            best_checkpoint_path = str(save_best_checkpoint(config, "depth", checkpoint_payload))
            best_map50_record = {
                **epoch_result.event,
                "checkpoint": epoch_result.checkpoint_path,
                "eval_summary": epoch_result.eval_summary_path,
                "best_checkpoint": best_checkpoint_path,
            }

        # ── Best checkpoint by validation latency ──
        epoch_latency_ms = float(latency_metrics["eval_latency_ms"])
        if best_latency_ms is None or epoch_latency_ms < best_latency_ms:
            best_latency_ms = epoch_latency_ms
            latency_payload = epoch_result.checkpoint_payload
            best_latency_checkpoint_path = str(
                save_best_latency_checkpoint(config, "depth", latency_payload)
            )
            best_latency_record = {
                **epoch_result.event,
                "checkpoint": epoch_result.checkpoint_path,
                "eval_summary": epoch_result.eval_summary_path,
                "best_latency_checkpoint": best_latency_checkpoint_path,
            }

        last_result = epoch_result

    if last_result is None:
        raise ValueError("depth_ppo runner did not execute any epoch")
    final_report = build_depth_final_report(
        config,
        last_result,
        best_checkpoint_path,
        best_latency_checkpoint_path,
        best_map50_record,
        best_latency_record,
        baseline_reference,
    )
    write_final_report(config, final_report)
    return final_report


def get_eval_model_from_agent(
    agent: IndependentDepthPPOAgent,
    config: "TrainConfig",
    detector_checkpoint_override: str | None = None,
) -> torch.nn.Module:
    """Rebuild detector model with current RL agent attached, for eval."""
    from RLUpdate.src.modeling import build_model_wrapper

    device = torch.device(config.runtime.device)
    pretrain_weights = detector_checkpoint_override or config.model.base_detector_pth
    wrapper = build_model_wrapper(
        config.model.size, num_classes=90,
        pretrain_weights=pretrain_weights, device=str(device),
    )
    model = wrapper.model.model.to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    controller = IndependentRLController(
        depth_agent=agent, query_agent=None, complexity_query_budgets=None,
    ).to(device)
    model.set_rl_agent(controller)
    model.eval()
    return model


def pick_stage_value(report: dict[str, Any], *keys: str) -> str:
    """从阶段报告里挑出关键路径字段。"""
    for key in keys:
        value = report.get(key)
        if value:
            return str(value)
    raise ValueError(f"Expected one of {keys} in stage report, got keys={sorted(report)}")


def load_depth_agent_checkpoint(config: "TrainConfig", checkpoint_path: str | Path) -> IndependentDepthPPOAgent:
    """从已有 depth PPO checkpoint 恢复 agent，用于 cycle 后续阶段热启动。"""
    from RLUpdate.src.checkpoint_adapter import build_independent_depth_agent_from_checkpoint
    from RLUpdate.src.modeling import get_model_spec

    detector_hidden_dim = int(get_model_spec(config.model.size).config_cls()().hidden_dim)
    depth_agent, _ = build_independent_depth_agent_from_checkpoint(
        checkpoint_path,
        detector_feature_dim=detector_hidden_dim,
        device=config.runtime.device,
    )
    return depth_agent


def with_stage_output_dir(
    config: "TrainConfig",
    *,
    stage_dir: Path,
    mode: str | None = None,
    base_detector_pth: str | None = None,
) -> "TrainConfig":
    """为某个 stage 派生一份输出目录独立的配置。"""
    next_model = config.model if base_detector_pth is None else replace(config.model, base_detector_pth=base_detector_pth)
    return replace(
        config,
        mode=mode or config.mode,
        model=next_model,
        runtime=replace(config.runtime, output_dir=stage_dir),
    )


def run_depth_cycle(
    config: "TrainConfig",
    *,
    depth_runner: Callable[["TrainConfig"], dict[str, Any]] = run_depth_ppo,
    detector_runner: Callable[..., dict[str, Any]] = run_detector_adapt,
) -> dict[str, Any]:
    """运行 depth PPO -> detector adapt -> depth PPO 的三阶段流程。"""
    cycle_output_dir = log_dir(config)

    stage_a = depth_runner(
        with_stage_output_dir(
            config,
            mode="depth_ppo",
            stage_dir=cycle_output_dir / "stage_a_depth_ppo",
        )
    )
    depth_checkpoint = pick_stage_value(stage_a, "best_checkpoint", "checkpoint")

    stage_b = detector_runner(
        with_stage_output_dir(
            config,
            stage_dir=cycle_output_dir / "stage_b_detector_adapt",
        ),
        depth_checkpoint_path=depth_checkpoint,
        detector_checkpoint_path=config.model.base_detector_pth,
    )
    detector_checkpoint = pick_stage_value(stage_b, "final_checkpoint")

    # Stage C: 从 Stage A checkpoint 热启动 agent，保留 CCM/actor/critic
    stage_c_agent = load_depth_agent_checkpoint(config, depth_checkpoint)
    stage_c = depth_runner(
        with_stage_output_dir(
            config,
            mode="depth_ppo",
            stage_dir=cycle_output_dir / "stage_c_depth_ppo_retrain",
            base_detector_pth=detector_checkpoint,
        ),
        agent=stage_c_agent,
    )

    report = {
        "status": "completed",
        "mode": "depth_cycle",
        "output_dir": str(cycle_output_dir),
        "best_checkpoint": stage_c.get("best_checkpoint"),
        "checkpoint": stage_c.get("checkpoint"),
        "stage_a": stage_a,
        "stage_b": stage_b,
        "stage_c": stage_c,
        "knowledge_transfer": {
            "stage_a_agent_checkpoint": depth_checkpoint,
            "stage_b_detector_checkpoint": detector_checkpoint,
            "stage_c_agent_initialized_from": "stage_a",
            "note": "Stage C RL agent hot-started from Stage A checkpoint, preserving actor/critic/CCM weights.",
            "git_commit_consistent": len(
                {
                    value
                    for value in (
                        stage_a.get("git_commit"),
                        stage_b.get("git_commit"),
                        stage_c.get("git_commit"),
                    )
                    if value is not None
                }
            ) <= 1,
        },
    }
    report = with_artifact_provenance(config, report)
    write_cycle_report(config, report)
    write_final_report(config, report)
    return report


__all__ = [
    "RolloutResult",
    "get_eval_model_from_agent",
    "get_or_build_coco_eval_suite",
    "run_depth_cycle",
    "run_depth_ppo",
    "run_epoch_mAP_eval",
    "with_stage_output_dir",
]
