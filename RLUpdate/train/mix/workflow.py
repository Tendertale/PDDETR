# ------------------------------------------------------------------------

# ------------------------------------------------------------------------

"""Mix 训练 — Depth PPO + Query DPO 联合收敛 (A→B→C 三阶段编排).

Stage A (可选): depth_ppo — 独立深度策略探索
Stage B (可选): detector_adapt — 适配 detector 到深度策略
Stage C (核心): joint_train — Depth PPO + Query DPO 在同一 rollout 上联合收敛

"""

from __future__ import annotations

import csv
import itertools
import json
import subprocess
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping

import torch
import torch.nn.functional as F

from RLUpdate.src.agents import IndependentDepthPPOAgent, IndependentRLController
from RLUpdate.src.config import MixJointConfig, MixTrainStages
from RLUpdate.train.config import save_checkpoint_artifact
from RLUpdate.train.config import parse_latency_profile_file
from RLUpdate.train.config import with_artifact_provenance
from RLUpdate.train.config import write_cycle_report
from RLUpdate.train.config import write_final_report
from RLUpdate.train.depth.workflow import (
    get_eval_model_from_agent,
    get_or_build_coco_eval_suite,
    run_epoch_mAP_eval,
    _reset_actor_weights_and_optimizer,
)
from RLUpdate.train.git_provenance import build_commit_message
from RLUpdate.train.git_provenance import commit_after_train_artifacts
from RLUpdate.train.git_provenance import REPO_ROOT
from RLUpdate.src.complexity import ComplexityBuckets, build_count_bucket_targets, compute_ccm_aux_targets
from RLUpdate.src.dpo_scorer import InferenceQuerySelector, QueryDPOScorer, compute_dpo_loss
from RLUpdate.src.eval import run_latency_eval
from RLUpdate.src.ppo import compute_gae, ppo_clipped_actor_critic_loss
from RLUpdate.src.reward import (
    compute_action_distribution_collapse_penalty,
    compute_batch_detection_proxy,
    compute_ppo_rewards,
)
from RLUpdate.src.rollout import PPOTransition, PPOTransitionBuffer
from RLUpdate.train.query.workflow import CandidateResult, PreferencePair, construct_dominance_pairs
from rfdetr.util.logger import get_logger

if TYPE_CHECKING:
    from RLUpdate.train.config import TrainConfig

logger = get_logger()
COMPLEXITY_BUCKETS = ComplexityBuckets()


# ─────────────────────────────────────────────────────────────────────
# 数据容器
# ─────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class JointRolloutResult:
    buffer: PPOTransitionBuffer
    metrics: Mapping[str, float]
    dpo_pairs: list[PreferencePair]


def _load_detector_model_state(checkpoint_path: str) -> dict[str, torch.Tensor]:
    """读取 Stage B detector checkpoint 里的完整模型权重。

    Stage C 当前不更新 detector 参数，因此最终联合 checkpoint 直接
    封装 Stage B 的完整 detector state，避免只留下 RL 控制器而丢失
    可复现实验所需的 detector 权重。
    """
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Detector checkpoint must be a dictionary, got {type(checkpoint)!r}")
    model_state = checkpoint.get("model")
    if not isinstance(model_state, dict):
        raise ValueError(f"Detector checkpoint missing model state_dict: {checkpoint_path}")
    tensor_state = {
        key: value
        for key, value in model_state.items()
        if torch.is_tensor(value) and not str(key).startswith("rl_agent.")
    }
    if not tensor_state:
        raise ValueError(f"Detector checkpoint contains no tensor weights: {checkpoint_path}")
    return tensor_state


def build_mix_checkpoint_payload(
    *,
    epoch: int,
    model_size: str,
    detector_checkpoint: str,
    detector_model_state: dict[str, torch.Tensor],
    depth_agent_state: dict[str, torch.Tensor],
    query_scorer_state: dict[str, torch.Tensor],
    depth_candidates: tuple[int, ...],
    query_candidates: tuple[int, ...],
    event: Mapping[str, Any],
    git_commit: str | None = None,
) -> dict[str, Any]:
    """构造 Stage C 的联合 checkpoint。

    这里同时保存：
    - `model`: 完整 detector 权重，供 joint checkpoint / 复现实验使用
    - `depth_agent`: 深度策略
    - `query_scorer`: Query DPO scorer
    """
    payload = {
        "mode": "mix_joint",
        "epoch": int(epoch),
        "model_size": str(model_size),
        "detector_checkpoint": str(detector_checkpoint),
        "model": detector_model_state,
        "depth_agent": depth_agent_state,
        "query_scorer": query_scorer_state,
        "depth_candidates": list(depth_candidates),
        "query_candidates": list(query_candidates),
        "metrics": {k: v for k, v in event.items() if v is None or isinstance(v, (int, float))},
    }
    if git_commit is not None:
        payload["git_commit"] = git_commit
    return payload


# ─────────────────────────────────────────────────────────────────────
# 工具函数
# ─────────────────────────────────────────────────────────────────────

def _load_depth_agent(checkpoint_path: str, device: str) -> IndependentDepthPPOAgent:
    from RLUpdate.src.checkpoint_adapter import build_independent_depth_agent_from_checkpoint
    from RLUpdate.src.modeling import get_model_spec

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model_size = checkpoint.get("model_size", "base")
    detector_hidden_dim = int(get_model_spec(model_size).config_cls()().hidden_dim)

    agent, _ = build_independent_depth_agent_from_checkpoint(
        checkpoint_path,
        detector_feature_dim=detector_hidden_dim,
        device=device,
    )
    return agent


def _build_query_budget_index_map(candidates: tuple[int, ...]) -> dict[int, int]:
    return {v: i for i, v in enumerate(candidates)}


def _select_query_budget_from_scorer(
    *,
    query_scorer: QueryDPOScorer,
    state_feature: torch.Tensor,
    query_candidates: tuple[int, ...],
) -> tuple[int, int]:
    """Pick the highest-scoring query budget for the current image.

    2026-05-20: Stage C now uses the DPO scorer to choose the executed query
    budget during rollout, instead of keeping query fixed at detector default.
    """
    if not query_candidates:
        raise ValueError("query_candidates must not be empty")
    selector = InferenceQuerySelector(query_scorer=query_scorer, query_candidates=query_candidates)
    score_tensor = selector.score_candidates(state_feature)
    chosen_idx = int(torch.argmax(score_tensor, dim=-1).item())
    return int(query_candidates[chosen_idx]), chosen_idx


def _pick_best_checkpoint(report: dict[str, Any], *keys: str) -> str:
    for key in keys:
        value = report.get(key)
        if value:
            return str(value)
    raise ValueError(f"Expected one of {keys} in stage report, got keys={sorted(report)}")


def _resolve_reused_checkpoint(stage_name: str, checkpoint_path: str | None) -> str:
    """校验用户提供的复用 checkpoint 路径。"""
    if not checkpoint_path:
        raise ValueError(f"mix_train skip {stage_name} requires an explicit checkpoint path")
    resolved = Path(checkpoint_path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"{stage_name} checkpoint not found: {resolved}")
    return str(resolved)


def _write_mix_csv(path: Path, rows: list[dict[str, Any]], preferred_fields: list[str]) -> None:
    """Write mix_train scalar logs to CSV tables.

    2026-05-20: Stage C emits separate CSV tables for train, evaluation,
    and latency metrics so long runs do not require post-hoc JSONL parsing.
    """
    if not rows:
        return
    normalized_fields = list(preferred_fields)
    if "git_commit" not in normalized_fields:
        normalized_fields.append("git_commit")
    extra_fields = sorted({key for row in rows for key in row if key not in normalized_fields})
    fieldnames = normalized_fields + extra_fields
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: _csv_cell(row.get(key))
                for key in fieldnames
            })


def _csv_cell(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return json.dumps(value, ensure_ascii=False)


def _write_single_stage_eval_summary(run_dir: Path, *, device: str | None) -> Path:
    """调用 summarize 脚本生成当前 run 的单次汇总 CSV。"""
    output_path = run_dir / "stage_eval_summary.csv"
    command = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "collect_results.py"),
        "--base-dir",
        str(run_dir.parent),
        "--start",
        run_dir.name,
        "--end",
        run_dir.name,
        "--run-latency",
    ]
    if device:
        command.extend(["--device", str(device)])
    result = subprocess.run(
        command,
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    output_path.write_text(result.stdout, encoding="utf-8")
    return output_path


def _build_real_latency_dpo_pairs(
    *,
    model,
    samples: torch.Tensor,
    targets: list[dict[str, Any]],
    state_feature: torch.Tensor,
    query_candidates: tuple[int, ...],
    depth: int,
    latency_map: dict[tuple[int, int], float],
    device: torch.device,
) -> list[PreferencePair]:
    """枚举当前图像的 query budgets，构造真实延迟 dominance DPO pair。

    2026-05-20: Stage C Query DPO 不再用 scorer self-play 选 rejected；
    每个候选 budget 都实际跑一次 detector proxy，并与标定 latency 共同构造偏好。
    latency_map 预期来自 `RLUpdate.src.calibrate.run_calibration` 的输出 JSON。
    """
    from RLUpdate.src.calibrate import FixedActionController

    missing = [(int(depth), int(budget)) for budget in query_candidates if (int(depth), int(budget)) not in latency_map]
    if missing:
        raise ValueError(f"latency_map missing Stage C DPO entries: {missing[:5]}")

    budget_index_map = _build_query_budget_index_map(query_candidates)
    pair_state = state_feature.detach()
    results: list[CandidateResult] = []
    for budget in query_candidates:
        controller = FixedActionController(num_layers=int(depth), num_queries=int(budget)).to(device)
        model.set_rl_agent(controller)
        with torch.no_grad():
            outputs = model(samples, targets=targets)
        results.append(CandidateResult(
            budget=int(budget),
            budget_index=budget_index_map[int(budget)],
            accuracy_proxy=float(compute_batch_detection_proxy(outputs, targets).mean().item()),
            latency_ms=float(latency_map[(int(depth), int(budget))]),
            state_feature=pair_state,
        ))

    return construct_dominance_pairs({0: results})


# ─────────────────────────────────────────────────────────────────────
# 联合 Rollout
# ─────────────────────────────────────────────────────────────────────

def collect_joint_rollout(
    *,
    depth_agent: IndependentDepthPPOAgent,
    query_scorer: QueryDPOScorer | None,
    query_candidates: tuple[int, ...],
    detector_pth: str,
    dataset_dir: str,
    model_size: str = "base",
    rollout_steps: int = 64,
    accuracy_coef: float = 0.1,
    speed_coef: float = 1.0,
    complexity_coef: float = 0.05,
    enable_latency_reward: bool = False,
    latency_profile_json: str | None = None,
    build_dpo_pairs: bool = False,
    device_str: str = "cuda",
    num_workers: int = 2,
) -> JointRolloutResult:
    from torch.utils.data import DataLoader, SequentialSampler

    from RLUpdate.src.modeling import build_model_wrapper
    from rfdetr.datasets import build_dataset
    from rfdetr.util import misc as utils

    device = torch.device(device_str)
    wrapper = build_model_wrapper(model_size, num_classes=90, pretrain_weights=detector_pth, device=str(device))
    model_args = wrapper.model.args
    model_args.dataset_file = "coco"
    model_args.dataset_dir = str(dataset_dir)
    model_args.coco_path = str(dataset_dir)
    model_args.device = str(device)
    model_args.batch_size = 1
    model_args.num_workers = num_workers
    model_args.square_resize_div_64 = True
    dataset = build_dataset(image_set="train", args=model_args, resolution=wrapper.model.resolution)
    loader = DataLoader(dataset, batch_size=1, sampler=SequentialSampler(dataset),
                        drop_last=False, collate_fn=utils.collate_fn, num_workers=num_workers)

    model = wrapper.model.model.to(device)
    for p in model.parameters():
        p.requires_grad_(False)

    # 二维 (depth, query) latency profile 解析，输入应为 calibrate.py 的输出 JSON
    # (P0-1, 2026-05-13; 2026-05-20: real-latency pair 枚举也复用此标定表).
    latency_map: dict[tuple[int, int], float] = {}
    latency_reference_ms: float | None = None
    if enable_latency_reward and latency_profile_json:
        latency_map = parse_latency_profile_file(latency_profile_json)
        if latency_map:
            latency_reference_ms = max(latency_map.values())
    if enable_latency_reward and not latency_map:
        raise ValueError(
            "mix real-latency PPO/DPO requires a valid calibration table from RLUpdate.src.calibrate"
        )

    query_selector = (
        InferenceQuerySelector(query_scorer=query_scorer, query_candidates=query_candidates).to(device)
        if query_scorer is not None
        else None
    )
    controller = IndependentRLController(
        depth_agent=depth_agent,
        query_agent=query_selector,
        complexity_query_budgets=None,
    ).to(device)
    model.set_rl_agent(controller)
    model.train()
    depth_agent.train()
    if query_scorer is not None:
        query_scorer.train()

    buffer = PPOTransitionBuffer()
    dpo_pairs: list[PreferencePair] = []
    accuracy_values: list[float] = []
    reward_values: list[float] = []
    layer_values: list[float] = []
    query_values: list[float] = []
    complexity_values: list[float] = []
    complexity_target_values: list[float] = []

    for samples, targets in itertools.islice(itertools.cycle(loader), rollout_steps):
        samples = samples.to(device)
        moved_targets = [{k: v.to(device) if torch.is_tensor(v) else v for k, v in t.items()} for t in targets]
        outputs = model(samples, targets=moved_targets)
        rl_meta = outputs.get("rl_meta")
        if not rl_meta:
            raise ValueError("Joint rollout requires rl_meta in detector outputs")

        action_dict = rl_meta["action_dict"]
        executed_layers = rl_meta["executed_layers"].reshape(-1)
        raw_action = action_dict["raw_depth_action"].reshape(-1)
        depth_log_prob = rl_meta["log_prob"]["depth"].reshape(-1)
        depth_value = rl_meta["value"]["depth"].reshape(-1)
        executed_query = action_dict.get("num_queries")
        if executed_query is None and latency_map:
            executed_query = torch.full_like(executed_layers, int(getattr(model_args, "num_queries", 300)))
        accuracy_proxy = compute_batch_detection_proxy(outputs, moved_targets)
        complexity_target = build_count_bucket_targets(
            torch.tensor([int(t.get("labels", torch.empty(0)).shape[0]) for t in moved_targets],
                         dtype=torch.long, device=device),
            COMPLEXITY_BUCKETS,
        )
        complexity_score = action_dict.get("complexity_score")
        if complexity_score is None:
            complexity_score = complexity_target.to(dtype=torch.float32) / max(1, COMPLEXITY_BUCKETS.num_buckets - 1)
        else:
            complexity_score = complexity_score.reshape(-1).to(device=device, dtype=torch.float32).clamp(0.0, 1.0)

        # Speed-only reward (v7): accuracy validated at epoch boundary via COCO mAP.
        # Collapse penalty applied at buffer level via compute_action_distribution_collapse_penalty.
        # 2026-05-20: latency-enabled mix passes executed query + calibration
        # map into PPO reward instead of only using latency for DPO pairs.
        reward = compute_ppo_rewards(
            actions=executed_layers,
            executed_depth=executed_layers.to(dtype=torch.float32),
            max_depth=max(depth_agent.action_space.candidates),
            min_depth=min(depth_agent.action_space.candidates),
            speed_coef=speed_coef,
            complexity_score=complexity_score,
            complexity_coef=complexity_coef,
            executed_query=executed_query,
            latency_map=latency_map if latency_map else None,
        )

        # 2026-05-20: store CCM aux_target in rollout; update step computes
        # aux_loss from one CCM forward, matching depth PPO.
        aux_targets = compute_ccm_aux_targets(moved_targets)
        if aux_targets is None:
            aux_targets = torch.zeros((executed_layers.numel(), 3), dtype=torch.float32)
        if aux_targets.shape[0] != executed_layers.numel():
            raise ValueError(
                "CCM aux_target batch size must match executed depth actions, "
                f"got {aux_targets.shape[0]} and {executed_layers.numel()}"
            )
        aux_targets = aux_targets.to(device=device)

        # ═══ Stage C 诊断: 第一个 batch 打印 CCM + scorer 状态 ═══
        if len(complexity_values) == 0:
            logger.info("[DIAG] === Stage C batch-0 诊断 ===")
            logger.info("[DIAG] CCM score: %s", complexity_score.tolist())
            logger.info("[DIAG] CCM target (GT bucket): %s", complexity_target.tolist())
            qs = action_dict.get("query_scores")
            if qs is not None:
                logger.info("[DIAG] query_scores per-candidate mean: %s", qs.mean(dim=0).tolist())
                logger.info("[DIAG] query argmax index: %s", qs.argmax(dim=-1).tolist())
            logger.info("[DIAG] executed_layers: %s", executed_layers.tolist())
            eq = action_dict.get("num_queries")
            if eq is not None:
                logger.info("[DIAG] executed_queries: %s", eq.tolist())

        for idx in range(executed_layers.numel()):
            buffer.add(PPOTransition(
                state=rl_meta["state_feature"][idx],
                complexity_input=rl_meta["complexity_input"][idx],
                complexity_spatial_shapes=rl_meta["complexity_spatial_shapes"],
                raw_action=raw_action[idx],
                action=executed_layers[idx],
                old_log_prob=depth_log_prob[idx].detach(),
                value=depth_value[idx].detach(),
                reward=reward[idx].detach(),
                done=torch.tensor(idx == executed_layers.numel() - 1, device=device),
                complexity_score=complexity_score[idx],
                complexity_target=complexity_target[idx],
                aux_target=aux_targets[idx],
            ))
        accuracy_values.append(float(accuracy_proxy.item()))
        reward_values.append(float(reward.mean().item()))
        layer_values.append(float(executed_layers.item()))
        if executed_query is not None:
            query_values.append(float(executed_query.item()))
        complexity_values.append(float(complexity_score.mean().item()))
        complexity_target_values.append(float((complexity_target.to(dtype=torch.float32) / max(1, COMPLEXITY_BUCKETS.num_buckets - 1)).mean().item()))

        if build_dpo_pairs and query_scorer is not None and latency_map:
            try:
                dpo_pairs.extend(_build_real_latency_dpo_pairs(
                    model=model,
                    samples=samples,
                    targets=moved_targets,
                    state_feature=rl_meta["state_feature"],
                    query_candidates=query_candidates,
                    depth=int(executed_layers.reshape(-1)[0].item()),
                    latency_map=latency_map,
                    device=device,
                ))
            finally:
                model.set_rl_agent(controller)

    count = max(1, len(reward_values))
    return JointRolloutResult(
        buffer=buffer,
        metrics={
            "accuracy_proxy_mean": sum(accuracy_values) / count,
            "reward_mean": sum(reward_values) / count,
            "mean_executed_layers": sum(layer_values) / count,
            "mean_executed_queries": (sum(query_values) / max(1, len(query_values))) if query_values else 0.0,
            "complexity_score_mean": sum(complexity_values) / count,
            "complexity_target_mean": sum(complexity_target_values) / max(1, len(complexity_target_values)),
            "speed_reward_enabled": 1.0,  # speed term always on; latency_reference_ms marks real-latency mode
            "latency_reference_ms": latency_reference_ms,
        },
        dpo_pairs=dpo_pairs,
    )


# ─────────────────────────────────────────────────────────────────────
# 联合 PPO Epoch
# ─────────────────────────────────────────────────────────────────────

def run_joint_epoch(
    *,
    depth_agent: IndependentDepthPPOAgent,
    depth_optimizer,
    query_scorer: QueryDPOScorer | None,
    query_optimizer,
    query_candidates: tuple[int, ...],
    detector_pth: str,
    dataset_dir: str,
    model_size: str,
    joint_cfg,
    build_dpo_pairs: bool = True,
    device_str: str = "cuda",
    entropy_coef_override: float | None = None,
) -> dict[str, Any]:
    rollout = collect_joint_rollout(
        depth_agent=depth_agent,
        query_scorer=query_scorer,
        query_candidates=query_candidates,
        detector_pth=detector_pth,
        dataset_dir=dataset_dir,
        model_size=model_size,
        rollout_steps=joint_cfg.rollout_steps,
        accuracy_coef=joint_cfg.accuracy_coef,
        speed_coef=joint_cfg.speed_coef,
        complexity_coef=joint_cfg.complexity_coef,
        enable_latency_reward=joint_cfg.enable_latency_reward,
        latency_profile_json=joint_cfg.latency_profile_json,
        build_dpo_pairs=build_dpo_pairs,
        device_str=device_str,
    )

    # PPO update for depth agent
    full_batch = rollout.buffer.as_minibatch()
    collapse_penalty = compute_action_distribution_collapse_penalty(
        actions=full_batch.action,
        action_candidates=depth_agent.action_space.candidates,
        penalty_coef=joint_cfg.collapse_penalty_coef,
    )
    advantages, returns = compute_gae(
        rewards=full_batch.reward - collapse_penalty,
        values=full_batch.value,
        dones=full_batch.done,
    )

    ppo_losses = []
    for indices, minibatch in rollout.buffer.iter_indexed_minibatches(joint_cfg.minibatch_size, shuffle=True):
        # ── Single CCM forward if aux_target available ──
        complexity_loss = torch.zeros((), dtype=torch.float32)
        ccm_embedding = None
        if minibatch.aux_target is not None and depth_agent.complexity_module is not None:
            ccm_out = depth_agent.infer_complexity_from_input(
                minibatch.state,
                complexity_input=minibatch.complexity_input,
                complexity_spatial_shapes=minibatch.complexity_spatial_shapes,
            )
            if ccm_out is not None:
                ccm_embedding = ccm_out.embedding
                aux_target = minibatch.aux_target.to(device=ccm_embedding.device)
                aux_pred = depth_agent.complexity_module.aux_head(ccm_embedding)
                complexity_loss = F.mse_loss(aux_pred, aux_target, reduction="none").mean() * 0.01

        # ═══ Stage C 诊断: 第一个 minibatch 后打印 CCM 权重 ═══
        if len(ppo_losses) == 0 and depth_agent.complexity_module is not None:
            ccm = depth_agent.complexity_module
            logger.info("[DIAG] === CCM 权重诊断 (minibatch-0) ===")
            logger.info("[DIAG] CCM complexity_module exists: True")
            logger.info("[DIAG] CCM regressor weight norm: %.6f", ccm.regressor.weight.norm().item())
            logger.info("[DIAG] CCM aux_head weight norm: %.6f", ccm.aux_head.weight.norm().item())
            logger.info("[DIAG] CCM proj weight norm: %.6f", ccm.proj.weight.norm().item())
            logger.info("[DIAG] CCM counter[0] weight norm: %.6f", ccm.counter[0].weight.norm().item())
            if hasattr(ccm, 'regressor') and hasattr(ccm.regressor, 'bias'):
                logger.info("[DIAG] CCM regressor bias: %s", ccm.regressor.bias.detach().tolist())
            if ccm_embedding is not None:
                logger.info("[DIAG] CCM embedding mean±std: %.6f ± %.6f", ccm_embedding.mean().item(), ccm_embedding.std().item())
                logger.info("[DIAG] aux_pred  mean±std: %.6f ± %.6f", aux_pred.mean().item(), aux_pred.std().item())
                logger.info("[DIAG] aux_target mean±std: %.6f ± %.6f", aux_target.mean().item(), aux_target.std().item())
            else:
                logger.info("[DIAG] CCM embedding: None (aux_target might be None, ccm_out=None)")
            logger.info("[DIAG] complexity_loss (before coef): %.6f", complexity_loss.item())
        elif len(ppo_losses) == 0:
            logger.info("[DIAG] === CCM 权重诊断 (minibatch-0) SKIPPED ===")
            logger.info("[DIAG] depth_agent.complexity_module is None: %s", depth_agent.complexity_module is None)

        new_log_prob, values, entropy = depth_agent.evaluate_actions(
            minibatch.state, minibatch.raw_action,
            complexity_input=minibatch.complexity_input,
            complexity_spatial_shapes=minibatch.complexity_spatial_shapes,
            complexity_features=ccm_embedding,
        )
        losses = ppo_clipped_actor_critic_loss(
            new_log_prob=new_log_prob, old_log_prob=minibatch.old_log_prob,
            advantages=advantages[indices], returns=returns[indices],
            values=values, entropy=entropy,
            entropy_coef=entropy_coef_override if entropy_coef_override is not None else 0.01,
        )
        total_ppo_loss = losses["loss"] + float(joint_cfg.complexity_loss_coef) * complexity_loss
        depth_optimizer.zero_grad()
        total_ppo_loss.backward()
        torch.nn.utils.clip_grad_norm_(depth_agent.parameters(), max_norm=1.0)
        depth_optimizer.step()
        ppo_losses.append({"ppo": float(total_ppo_loss.item()), "complexity": float(complexity_loss.item())})

    mean_ppo_loss = sum(x["ppo"] for x in ppo_losses) / max(1, len(ppo_losses))

    # DPO update for query scorer.
    # 2026-05-20: consume rollout-time real-latency dominance pairs directly;
    # rejected budgets no longer come from scorer self-play.
    dpo_loss_val: float | None = None
    dpo_pair_count = len(rollout.dpo_pairs)
    if query_scorer is not None and query_optimizer is not None and rollout.dpo_pairs:
        dpo_losses = []
        scorer_device = next(query_scorer.parameters()).device
        for pair in rollout.dpo_pairs:
            state = pair.state_feature.to(device=scorer_device)
            chosen_idx = int(pair.chosen_idx)
            rejected_idx = int(pair.rejected_idx)
            if torch.is_tensor(state) and state.shape[0] > 1:
                state = state.mean(0, keepdim=True)
            chosen_tensor = torch.tensor([chosen_idx], device=scorer_device, dtype=torch.long)
            rejected_tensor = torch.tensor([rejected_idx], device=scorer_device, dtype=torch.long)
            score_chosen = query_scorer(state, chosen_tensor)
            score_rejected = query_scorer(state, rejected_tensor)
            loss = compute_dpo_loss(
                score_chosen, score_rejected,
                torch.ones_like(score_chosen), beta=joint_cfg.dpo_beta,
            )
            dpo_losses.append(loss)
        if dpo_losses:
            dpo_loss_val = float(torch.stack(dpo_losses).mean().item())
            total_dpo = torch.stack(dpo_losses).mean()
            query_optimizer.zero_grad()
            total_dpo.backward()
            query_optimizer.step()

    # ═══ Stage C 诊断: scorer 权重 + DPO 状态 ═══
    if query_scorer is not None:
        logger.info("[DIAG] === Scorer 诊断 ===")
        logger.info("[DIAG] scorer feat_enc[0] norm: %.6f", query_scorer.feature_encoder[0].weight.norm().item())
        logger.info("[DIAG] scorer scorer[0] norm: %.6f", query_scorer.scorer[0].weight.norm().item())
        logger.info("[DIAG] scorer budget_emb norm: %.6f", query_scorer.budget_embedding.weight.norm().item())
        logger.info("[DIAG] dpo_loss: %.6f, dpo_pairs: %d",
                     dpo_loss_val if dpo_loss_val is not None else -1.0,
                     dpo_pair_count)

    return {
        "epoch_reward_mean": float(rollout.metrics["reward_mean"]),
        "accuracy_proxy_mean": float(rollout.metrics["accuracy_proxy_mean"]),
        "mean_executed_layers": float(rollout.metrics["mean_executed_layers"]),
        "mean_executed_queries": float(rollout.metrics["mean_executed_queries"]),
        "complexity_score_mean": float(rollout.metrics["complexity_score_mean"]),
        "complexity_target_mean": float(rollout.metrics["complexity_target_mean"]),
        "speed_reward_enabled": float(rollout.metrics["speed_reward_enabled"]),
        "latency_reference_ms": (
            float(rollout.metrics["latency_reference_ms"])
            if rollout.metrics["latency_reference_ms"] is not None
            else None
        ),
        "ppo_loss_mean": mean_ppo_loss,
        "dpo_loss_mean": dpo_loss_val,
        "collapse_penalty": float(collapse_penalty.item()),
        "dpo_pairs_count": dpo_pair_count if dpo_pair_count > 0 else None,
        "num_unique_actions": int(len(set(full_batch.action.tolist()))),
    }


# ─────────────────────────────────────────────────────────────────────
# 顶层编排: A → B → C 三阶段
# ─────────────────────────────────────────────────────────────────────

def run_mix_train(config: "TrainConfig") -> dict[str, Any]:
    """运行 Depth PPO → Detector Adapt → Joint Train 三阶段流程。

    2026-05-16: 支持复用外部 Stage A/B checkpoint，按需跳过前置阶段后直接进入 Stage C。
    返回值与 depth_cycle 结构一致，便于 dispatch 统一处理。
    """
    from RLUpdate.src.modeling import get_model_spec

    cycle_output_dir = Path(config.runtime.output_dir)
    cycle_output_dir.mkdir(parents=True, exist_ok=True)
    mix_cfg = config.mix

    # ── Stage A: depth_ppo ──
    from RLUpdate.train.depth import run_depth_ppo, with_stage_output_dir

    if mix_cfg.skip_a:
        depth_checkpoint = _resolve_reused_checkpoint("stage_a", mix_cfg.stage_a_checkpoint)
        stage_a = with_artifact_provenance(config, {
            "status": "reused",
            "mode": "depth_ppo",
            "checkpoint": depth_checkpoint,
            "best_checkpoint": depth_checkpoint,
            "source": "user_provided_checkpoint",
        })
    else:
        stage_a_config = with_stage_output_dir(
            config,
            mode="depth_ppo",
            stage_dir=cycle_output_dir / "stage_a_depth_ppo",
        )
        stage_a = run_depth_ppo(stage_a_config)
        depth_checkpoint = _pick_best_checkpoint(stage_a, "best_checkpoint", "checkpoint")

    # ── Stage B: detector_adapt ──
    from RLUpdate.train.det.adapter import run_detector_adapt

    if mix_cfg.skip_b:
        detector_checkpoint = _resolve_reused_checkpoint("stage_b", mix_cfg.stage_b_checkpoint)
        stage_b = with_artifact_provenance(config, {
            "status": "reused",
            "mode": "depth_adapt",
            "final_checkpoint": detector_checkpoint,
            "source": "user_provided_checkpoint",
        })
    else:
        stage_b_config = with_stage_output_dir(
            config,
            mode="depth_adapt",
            stage_dir=cycle_output_dir / "stage_b_detector_adapt",
        )
        stage_b = run_detector_adapt(
            stage_b_config,
            depth_checkpoint_path=depth_checkpoint,
            detector_checkpoint_path=config.model.base_detector_pth,
        )
        detector_checkpoint = _pick_best_checkpoint(stage_b, "final_checkpoint")

    # ── Stage C: joint_train ──
    device = torch.device(config.runtime.device)
    model_size = config.model.size
    detector_hidden_dim = int(get_model_spec(model_size).config_cls()().hidden_dim)
    query_candidates = config.query.candidates
    depth_candidates = config.depth.candidates

    # 加载 Stage A 的 depth agent (热启动)
    depth_agent = _load_depth_agent(depth_checkpoint, str(device))
    depth_agent.train()

    # 初始化 Query DPO scorer
    query_scorer = QueryDPOScorer(
        feature_dim=detector_hidden_dim,
        hidden_dim=max(64, detector_hidden_dim // 2),
        num_budget_candidates=len(query_candidates),
    ).to(device)

    from RLUpdate.train.det.runtime import build_rl_optimizer, evaluate_policy_checkpoint
    from RLUpdate.train.config import write_eval_summary, write_train_log

    depth_optimizer = build_rl_optimizer(depth_agent.parameters(), lr=3e-4)
    query_optimizer = torch.optim.AdamW(query_scorer.parameters(), lr=3e-4)

    # 2026-05-16: Stage C 对齐 depth reward 重写后的配置语义，
    # 不再透传已删除的 tolerance / acc_penalty_coef 旧字段。
    # 构造 joint config（从 config.depth + config.query 合并）
    joint_cfg = MixJointConfig(
        epochs=config.depth.epochs,
        rollout_steps=config.depth.rollout_steps,
        minibatch_size=config.depth.minibatch_size,
        learning_rate=config.depth.learning_rate,
        accuracy_coef=config.depth.accuracy_coef,
        speed_coef=config.depth.speed_coef,
        complexity_coef=config.depth.complexity_coef,
        complexity_loss_coef=config.depth.complexity_loss_coef,
        collapse_penalty_coef=config.depth.collapse_penalty_coef,
        dpo_beta=config.query.dpo_beta,
        dpo_weight=0.5,
        freeze_ccm=False,
        enable_latency_reward=config.depth.enable_latency_reward,
        latency_profile_json=config.depth.latency_profile_json,
        pair_construction=config.query.pair_construction,
        images_per_epoch=config.query.images_per_epoch,
    )

    joint_dir = Path(config.runtime.output_dir) / "stage_c_joint"
    joint_dir.mkdir(parents=True, exist_ok=True)

    eval_suite = get_or_build_coco_eval_suite(
        str(config.dataset.dir), model_size, device,
        pretrain_weights=detector_checkpoint,
    )
    detector_model_state = _load_detector_model_state(detector_checkpoint)
    total_epochs = int(joint_cfg.epochs)
    logs: list[dict[str, Any]] = []
    best_map50: float | None = None
    best_latency_ms: float | None = None
    best_path = None
    best_latency_path = None
    latest_path = None
    best_map50_metrics: dict[str, Any] | None = None
    best_latency_metrics: dict[str, Any] | None = None
    consecutive_collapse = 0
    exploration_remaining = 0

    for epoch in range(1, total_epochs + 1):
        # ── 塌缩检测: 连续 N 轮 unique_actions==1 → Actor 重置 ──
        num_unique = int(logs[-1].get("num_unique_actions", 999)) if logs else 999
        if num_unique == 1:
            consecutive_collapse += 1
        else:
            consecutive_collapse = 0

        if consecutive_collapse >= 1:
            _reset_actor_weights_and_optimizer(depth_agent, depth_optimizer)
            consecutive_collapse = 0
            exploration_remaining = 3
            logs.append({
                "epoch": epoch,
                "event": "actor_reset",
                "reason": "policy collapsed to single action, actor reset + exploration window",
            })

        entropy_override = 0.1 if exploration_remaining > 0 else None
        event = run_joint_epoch(
            depth_agent=depth_agent,
            depth_optimizer=depth_optimizer,
            query_scorer=query_scorer,
            query_optimizer=query_optimizer,
            query_candidates=query_candidates,
            detector_pth=detector_checkpoint,
            dataset_dir=str(config.dataset.dir),
            model_size=model_size,
            joint_cfg=joint_cfg,
            build_dpo_pairs=True,
            device_str=str(device),
            entropy_coef_override=entropy_override,
        )
        if exploration_remaining > 0:
            exploration_remaining -= 1
        event["epoch"] = epoch
        logs.append(event)

        eval_metrics = {
            "accuracy_proxy_mean": event.get("accuracy_proxy_mean", 0.0),
            "reward_mean": event.get("epoch_reward_mean", 0.0),
            "collapse_penalty": event.get("collapse_penalty", 0.0),
            "mean_executed_layers": event.get("mean_executed_layers", 0.0),
        }
        eval_summary = evaluate_policy_checkpoint(eval_metrics)
        eval_summary_path = write_eval_summary(config, eval_summary)
        event["eval_summary"] = str(eval_summary_path)

        # ── COCO mAP eval on full val set ──
        eval_model = get_eval_model_from_agent(
            depth_agent, config,
            detector_checkpoint_override=detector_checkpoint,
        )
        map_metrics = run_epoch_mAP_eval(
            eval_model, eval_suite, device,
            header_suffix=f" [{epoch}/{total_epochs}]",
        )
        latency_metrics = run_latency_eval(
            eval_model,
            eval_suite["val_loader"],
            device,
            dec_layers=int(config.model.dec_layers),
        )
        event["map_50"] = map_metrics["map_50"]
        event["map_50_95"] = map_metrics["map_50_95"]
        event["eval_latency_ms"] = float(latency_metrics["eval_latency_ms"])
        event["latency_ms_mean"] = float(latency_metrics["latency_ms_mean"])
        event["latency_ms_p50"] = float(latency_metrics["latency_ms_p50"])
        event["latency_ms_p90"] = float(latency_metrics["latency_ms_p90"])
        event["latency_ms_p95"] = float(latency_metrics["latency_ms_p95"])
        event["fps"] = float(latency_metrics["fps"])
        event["action_distribution"] = latency_metrics.get("action_distribution", {})
        event["per_action_latency_ms"] = latency_metrics.get("per_action_latency_ms", {})
        logger.info(
            "mix_train Stage C epoch %d/%d mAP@50=%.4f mAP@50:95=%.4f latency=%.4fms fps=%.2f",
            epoch,
            total_epochs,
            map_metrics["map_50"],
            map_metrics["map_50_95"],
            float(latency_metrics["eval_latency_ms"]),
            float(latency_metrics["fps"]),
        )
        write_train_log(config, {
            "mode": "mix_joint",
            "epoch": epoch,
            "event": "coco_eval",
            "map_50": map_metrics["map_50"],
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

        payload = build_mix_checkpoint_payload(
            epoch=epoch,
            model_size=model_size,
            detector_checkpoint=detector_checkpoint,
            detector_model_state=detector_model_state,
            depth_agent_state=depth_agent.state_dict(),
            query_scorer_state=query_scorer.state_dict(),
            depth_candidates=depth_candidates,
            query_candidates=query_candidates,
            event=event,
            git_commit=config.provenance.git_commit if config.provenance is not None else None,
        )
        latest_path = joint_dir / "mix_latest.pth"
        save_checkpoint_artifact(latest_path, config, payload)
        # ── Best checkpoint by validation mAP@50 ──
        if best_map50 is None or map_metrics["map_50"] > best_map50:
            best_map50 = map_metrics["map_50"]
            best_path = joint_dir / "mix_best.pth"
            save_checkpoint_artifact(best_path, config, payload)
            best_map50_metrics = {
                **event,
                "checkpoint": str(latest_path) if latest_path else None,
                "best_checkpoint": str(best_path),
            }
        # ── Best checkpoint by validation latency ──
        epoch_latency_ms = float(latency_metrics["eval_latency_ms"])
        if best_latency_ms is None or epoch_latency_ms < best_latency_ms:
            best_latency_ms = epoch_latency_ms
            best_latency_path = joint_dir / "mix_best_latency.pth"
            save_checkpoint_artifact(best_latency_path, config, payload)
            best_latency_metrics = {
                **event,
                "checkpoint": str(latest_path) if latest_path else None,
                "best_latency_checkpoint": str(best_latency_path),
            }

    csv_rows = [with_artifact_provenance(config, dict(entry)) for entry in logs]
    train_log_path = joint_dir / "train_log.jsonl"
    train_log_path.write_text(
        "\n".join(json.dumps(entry, ensure_ascii=False) for entry in csv_rows),
        encoding="utf-8",
    )
    train_csv = joint_dir / "train_log.csv"
    evaluation_csv = joint_dir / "evaluation_metrics.csv"
    latency_csv = joint_dir / "latency_metrics.csv"
    metric_rows = [
        row for row in csv_rows
        if "epoch_reward_mean" in row or "accuracy_proxy_mean" in row
    ]
    _write_mix_csv(
        train_csv,
        csv_rows,
        [
            "epoch",
            "event",
            "epoch_reward_mean",
            "accuracy_proxy_mean",
            "mean_executed_layers",
            "mean_executed_queries",
            "complexity_score_mean",
            "complexity_target_mean",
            "ppo_loss_mean",
            "dpo_loss_mean",
            "collapse_penalty",
            "dpo_pairs_count",
            "num_unique_actions",
            "speed_reward_enabled",
            "latency_reference_ms",
            "eval_summary",
        ],
    )
    _write_mix_csv(
        evaluation_csv,
        metric_rows,
        [
            "epoch",
            "accuracy_proxy_mean",
            "epoch_reward_mean",
            "ppo_loss_mean",
            "dpo_loss_mean",
            "collapse_penalty",
            "dpo_pairs_count",
            "num_unique_actions",
            "complexity_score_mean",
            "complexity_target_mean",
        ],
    )
    _write_mix_csv(
        latency_csv,
        metric_rows,
        [
            "epoch",
            "mean_executed_layers",
            "mean_executed_queries",
            "speed_reward_enabled",
            "latency_reference_ms",
            "dpo_pairs_count",
        ],
    )

    report = {
        "status": "completed",
        "mode": "mix_train",
        "output_dir": str(cycle_output_dir),
        "best_checkpoint": str(best_path) if best_path else None,
        "best_latency_checkpoint": str(best_latency_path) if best_latency_path else None,
        "best_map50": best_map50,
        "best_map50_metrics": best_map50_metrics,
        "best_latency_metrics": best_latency_metrics,
        "checkpoint": str(latest_path) if latest_path else None,
        "eval_summary": str(eval_summary_path) if logs else None,
        "csv_outputs": {
            "train_log": str(train_csv),
            "evaluation_metrics": str(evaluation_csv),
            "latency_metrics": str(latency_csv),
        },
        "stage_a": stage_a,
        "stage_b": stage_b,
        "stage_c_metrics": csv_rows[-1] if logs else {},
        "knowledge_transfer": {
            "stage_a_agent_checkpoint": depth_checkpoint,
            "stage_b_detector_checkpoint": detector_checkpoint,
            "stage_c_agent_initialized_from": "stage_a",
            "git_commit_consistent": len(
                {
                    value
                    for value in (
                        stage_a.get("git_commit"),
                        stage_b.get("git_commit"),
                        csv_rows[-1].get("git_commit") if logs else None,
                    )
                    if value is not None
                }
            ) <= 1,
        },
    }
    report = with_artifact_provenance(config, report)
    write_cycle_report(config, report)
    summary_path = _write_single_stage_eval_summary(cycle_output_dir, device=config.runtime.device)
    report["stage_eval_summary"] = str(summary_path)
    write_cycle_report(config, report)
    committed_sha = commit_after_train_artifacts(
        mode=config.mode,
        output_dir=cycle_output_dir,
        code_sha=config.provenance.git_commit if config.provenance is not None else "",
    )
    if committed_sha is not None and config.provenance is not None:
        report["auto_commit"] = {
            "git_commit": committed_sha,
            "commit_message": build_commit_message(
                config.mode,
                run_name=cycle_output_dir.name,
                code_sha=config.provenance.git_commit,
            ),
            "code_sha": config.provenance.git_commit,
        }
    write_final_report(config, report)
    return report


__all__ = [
    "build_mix_checkpoint_payload",
    "JointRolloutResult",
    "collect_joint_rollout",
    "run_joint_epoch",
    "run_mix_train",
]
