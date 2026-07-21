# ------------------------------------------------------------------------

# ------------------------------------------------------------------------

"""Query DPO 独立训练模块 — 离线 pairwise preference 构造 + Bradley-Terry scorer 训练。"""

from __future__ import annotations

import itertools
import json
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from RLUpdate.src.calibrate import FixedActionController
from RLUpdate.src.dpo_scorer import QueryDPOScorer, compute_dpo_loss
from RLUpdate.src.reward import compute_batch_detection_proxy
from RLUpdate.train.config import save_best_checkpoint
from RLUpdate.train.config import save_latest_checkpoint
from RLUpdate.train.config import with_artifact_provenance
from RLUpdate.train.config import write_final_report
from RLUpdate.train.config import write_train_log
from RLUpdate.train.config import parse_latency_profile_file

if TYPE_CHECKING:
    from RLUpdate.train.config import TrainConfig


@dataclass(frozen=True)
class CandidateResult:
    budget: int
    budget_index: int
    accuracy_proxy: float
    latency_ms: float
    state_feature: torch.Tensor


@dataclass(frozen=True)
class PreferencePair:
    state_feature: torch.Tensor
    chosen_idx: int
    rejected_idx: int


def collect_preference_pairs(
    *,
    detector_pth: str,
    dataset_dir: str,
    query_candidates: tuple[int, ...],
    depth: int = 3,
    images_per_epoch: int = 500,
    model_size: str = "base",
    latency_profile_json: str | None = None,
    device_str: str = "cuda",
    num_workers: int = 2,
) -> list[PreferencePair]:
    """离线圈评估：对每张图跑全部候选 budget，记录 accuracy_proxy + latency。

    使用 FixedActionController 强制固定 depth + 每个候选 query budget，
    不依赖任何 RL agent。这是"离线"部分——为 DPO 提供 ground-truth 偏好信号。
    """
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
    model.eval()

    # 加载 latency profile（如有）— 二维 key 解析: "depth_query"
    latency_map: dict[int, float] = {}
    if latency_profile_json:
        full_latency_map = parse_latency_profile_file(latency_profile_json)
        for (parsed_depth, parsed_query), value in full_latency_map.items():
            if parsed_depth == depth:
                latency_map[parsed_query] = float(value)

    per_image_results: dict[int, list[CandidateResult]] = OrderedDict()
    budget_index_map = {v: i for i, v in enumerate(query_candidates)}
    image_count = 0

    for samples, targets in itertools.islice(itertools.cycle(loader), images_per_epoch):
        samples = samples.to(device)
        moved_target = {k: v.to(device) if torch.is_tensor(v) else v for k, v in targets[0].items()}

        # 先用 full query 跑一次 backbone 拿到 state_feature
        model.set_rl_agent(None)
        with torch.no_grad():
            outputs = model(samples, targets=[moved_target])
        state_feat = outputs.get("rl_meta", {}).get("state_feature")
        if state_feat is not None:
            state_feat = state_feat.detach().cpu()
        else:
            # fallback: pooled backbone feature
            features, _ = model.backbone(samples)
            state_feat = features[-1].tensors.mean(dim=[2, 3]).detach().cpu()

        results = []
        for budget in query_candidates:
            budget_idx = budget_index_map[budget]
            controller = FixedActionController(num_layers=depth, num_queries=budget).to(device)
            model.set_rl_agent(controller)
            with torch.no_grad():
                outputs = model(samples, targets=[moved_target])
            acc = float(compute_batch_detection_proxy(outputs, [moved_target]).item())
            lat = latency_map.get(budget, float(depth))
            results.append(CandidateResult(
                budget=budget, budget_index=budget_idx,
                accuracy_proxy=acc, latency_ms=lat,
                state_feature=state_feat,
            ))

        per_image_results[image_count] = results
        image_count += 1
        if image_count >= images_per_epoch:
            break

    model.set_rl_agent(None)
    return construct_dominance_pairs(per_image_results)


def construct_dominance_pairs(
    per_image_results: dict[int, list[CandidateResult]],
) -> list[PreferencePair]:
    """Dual-criterion dominance rule (Plan 决策 7, 2026-05-13).

    budget_A ≻ budget_B 当且仅当:
      accuracy_A >= accuracy_B AND latency_A <= latency_B
      (至少一个严格不等式成立)

    对每张图枚举所有候选对，取 dominance gap 最大的 top-3 对。
    dominance gap = (acc_A - acc_B) + normalized(lat_B - lat_A)
    """
    pairs = []
    for _, results in per_image_results.items():
        n = len(results)
        if n < 2:
            continue
        lat_min = min(r.latency_ms for r in results)
        lat_range = max(r.latency_ms for r in results) - lat_min or 1.0

        candidates: list[tuple[float, CandidateResult, CandidateResult]] = []
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                a, b = results[i], results[j]
                if a.accuracy_proxy < b.accuracy_proxy:
                    continue
                if a.latency_ms > b.latency_ms:
                    continue
                if a.accuracy_proxy == b.accuracy_proxy and a.latency_ms == b.latency_ms:
                    continue
                acc_gap = a.accuracy_proxy - b.accuracy_proxy
                lat_gap = (b.latency_ms - a.latency_ms) / lat_range
                gap = acc_gap + lat_gap
                candidates.append((gap, a, b))

        candidates.sort(key=lambda x: x[0], reverse=True)
        for _, chosen, rejected in candidates[:3]:
            pairs.append(PreferencePair(
                state_feature=chosen.state_feature,
                chosen_idx=chosen.budget_index,
                rejected_idx=rejected.budget_index,
            ))

    return pairs


def run_query_dpo(config: "TrainConfig") -> dict[str, Any]:
    """Query DPO 训练入口。"""
    from RLUpdate.src.modeling import get_model_spec
    from RLUpdate.train.config import log_dir

    device = torch.device(config.runtime.device)
    detector_hidden_dim = int(get_model_spec(config.model.size).config_cls()().hidden_dim)

    query_candidates = config.query.candidates
    scorer = QueryDPOScorer(
        feature_dim=detector_hidden_dim,
        hidden_dim=max(64, detector_hidden_dim // 2),
        num_budget_candidates=len(query_candidates),
    ).to(device)

    optimizer = torch.optim.AdamW(scorer.parameters(), lr=config.query.learning_rate)
    output_dir = log_dir(config)
    best_loss = None
    final_loss = None

    for epoch in range(1, int(config.query.epochs) + 1):
        # 每 epoch 重新采集偏好对（可复现）
        pairs = collect_preference_pairs(
            detector_pth=config.model.base_detector_pth,
            dataset_dir=str(config.dataset.dir),
            query_candidates=query_candidates,
            depth=config.model.dec_layers,
            images_per_epoch=config.query.images_per_epoch,
            model_size=config.model.size,
            latency_profile_json=config.query.latency_profile_json,
            device_str=str(device),
            num_workers=config.runtime.num_workers,
        )

        if not pairs:
            continue

        losses = []
        for pair in pairs:
            state = pair.state_feature.to(device)
            if state.dim() == 4:
                state = state.mean(dim=[2, 3])
            if state.dim() == 1:
                state = state.unsqueeze(0)
            chosen_t = torch.tensor([pair.chosen_idx], device=device, dtype=torch.long)
            rejected_t = torch.tensor([pair.rejected_idx], device=device, dtype=torch.long)
            score_chosen = scorer(state, chosen_t)
            score_rejected = scorer(state, rejected_t)
            loss = compute_dpo_loss(score_chosen, score_rejected, torch.ones_like(score_chosen),
                                    beta=config.query.dpo_beta)
            losses.append(loss)

        if losses:
            mean_loss = torch.stack(losses).mean()
            optimizer.zero_grad()
            mean_loss.backward()
            optimizer.step()
            loss_val = float(mean_loss.item())
        else:
            loss_val = 0.0

        event = {
            "mode": "query_dpo",
            "epoch": epoch,
            "dpo_loss": loss_val,
            "pairs_count": len(pairs),
            "images_count": len(set(p.chosen_idx for p in pairs)) if pairs else 0,
        }
        write_train_log(config, event)
        final_loss = loss_val

        payload = {
            "mode": "query_dpo",
            "epoch": epoch,
            "model_size": config.model.size,
            "query_scorer": scorer.state_dict(),
            "query_candidates": list(query_candidates),
            "metrics": event,
        }
        save_latest_checkpoint(config, "query", payload)
        if best_loss is None or loss_val < best_loss:
            best_loss = loss_val
            save_best_checkpoint(config, "query", payload)

    report = with_artifact_provenance(config, {
        "status": "completed",
        "mode": "query_dpo",
        "epochs": config.query.epochs,
        "output_dir": str(output_dir),
        "best_dpo_loss": best_loss,
        "final_dpo_loss": final_loss,
        "checkpoint": str(output_dir / "query_latest.pth"),
        "best_checkpoint": str(output_dir / "query_best.pth") if best_loss is not None else None,
    })
    write_final_report(config, report)
    return report


__all__ = ["CandidateResult", "PreferencePair", "collect_preference_pairs", "construct_dominance_pairs", "run_query_dpo"]
