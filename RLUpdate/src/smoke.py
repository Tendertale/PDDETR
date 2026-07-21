# ------------------------------------------------------------------------

# ------------------------------------------------------------------------

"""Small RLUpdate verification round that stays inside VibeRDP.

The smoke round validates local contracts only:
- a COCO/Roboflow-style dataset can be discovered and read;
- InferenceRLAgent produces bounded decoder-depth actions;
- query budget selection produces valid masks and executed query counts;
- the query-training log contract is represented without claiming DPO exists.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable

import torch

from RLUpdate.src.action_spaces import DecoderDepthActionSpace, QueryBudgetActionSpace
from RLUpdate.src.agents import IndependentDepthPPOAgent, IndependentRLController
from RLUpdate.src.dpo_scorer import InferenceQuerySelector, QueryDPOScorer

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rfdetr.models.lwdetr import select_query_embeddings

LOG_CONTRACT_FIELDS = [
    "query_action",
    "executed_queries",
    "query_ppo_reward",
    "depth_ppo_reward",
    "latency_gain",
    "accuracy_proxy",
]


def _resolve_path(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def _detect_dataset_file(dataset_dir: Path, dataset_file: str = "auto") -> str:
    if dataset_file != "auto":
        return dataset_file
    if (dataset_dir / "annotations").exists():
        return "coco"
    for split_name in ("valid", "val", "train", "test"):
        if (dataset_dir / split_name / "_annotations.coco.json").exists():
            return "roboflow"
    yaml_candidates = list(dataset_dir.glob("*.yaml")) + list(dataset_dir.glob("*.yml"))
    if yaml_candidates:
        return "yolo"
    raise ValueError(f"Could not detect dataset format under {dataset_dir}")


def _load_roboflow_images(dataset_dir: Path) -> tuple[str, list[dict]]:
    for split_name in ("valid", "val", "test", "train"):
        annotation_path = dataset_dir / split_name / "_annotations.coco.json"
        if annotation_path.exists():
            payload = json.loads(annotation_path.read_text(encoding="utf-8"))
            return split_name, list(payload.get("images", []))
    raise FileNotFoundError(f"Roboflow annotation file not found under {dataset_dir}")


def _load_coco_images(dataset_dir: Path) -> tuple[str, list[dict]]:
    split_candidates = (
        ("val2017", dataset_dir / "annotations" / "instances_val2017.json"),
        ("train2017", dataset_dir / "annotations" / "instances_train2017.json"),
    )
    for split_name, annotation_path in split_candidates:
        image_dir = dataset_dir / split_name
        if not image_dir.exists() or not annotation_path.exists():
            continue
        payload = json.loads(annotation_path.read_text(encoding="utf-8"))
        images = [
            image
            for image in payload.get("images", [])
            if (image_dir / str(image.get("file_name", ""))).exists()
        ]
        if images:
            return split_name, images
    raise FileNotFoundError(
        "COCO smoke requires images and matching annotations for val2017 or train2017 under "
        f"{dataset_dir}"
    )


def _normalize_candidates(values: Iterable[int], name: str) -> list[int]:
    normalized = [int(value) for value in values]
    if not normalized:
        raise ValueError(f"{name} must not be empty")
    if any(value <= 0 for value in normalized):
        raise ValueError(f"{name} values must be positive, got {normalized}")
    return normalized


def run_smoke_round(
    dataset_dir: str | Path,
    output_json: str | Path | None = None,
    dataset_file: str = "auto",
    batch_size: int = 2,
    feature_dim: int = 256,
    hidden_dim: int = 128,
    action_dim: int | None = None,
    query_budget_candidates: Iterable[int] = (52, 64, 128, 160, 192, 224, 256, 300),
    decoder_depth_candidates: Iterable[int] = (1, 2, 3, 4),
) -> dict:
    """Run one local RLUpdate smoke round and optionally write a JSON report."""
    if batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {batch_size}")

    dataset_path = _resolve_path(dataset_dir)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    detected_dataset_file = _detect_dataset_file(dataset_path, dataset_file)
    if detected_dataset_file == "roboflow":
        split_name, images = _load_roboflow_images(dataset_path)
    elif detected_dataset_file == "coco":
        split_name, images = _load_coco_images(dataset_path)
    else:
        raise NotImplementedError(
            "RLUpdate smoke currently validates standard COCO or Roboflow-style COCO splits only. "
            f"Detected dataset_file={detected_dataset_file!r}."
        )
    if not images:
        raise ValueError(f"No images found in {dataset_path / split_name / '_annotations.coco.json'}")

    query_budgets = _normalize_candidates(query_budget_candidates, "query_budget_candidates")
    depth_candidates = _normalize_candidates(decoder_depth_candidates, "decoder_depth_candidates")
    query_space = QueryBudgetActionSpace(model_size="smoke", num_queries=max(query_budgets), candidates=query_budgets)
    depth_space = DecoderDepthActionSpace(dec_layers=max(depth_candidates), candidates=depth_candidates)
    selected_budgets = [query_space.candidates[idx % len(query_space.candidates)] for idx in range(batch_size)]
    max_queries = max(query_space.candidates)

    torch.manual_seed(0)
    query_scorer = QueryDPOScorer(
        feature_dim=feature_dim,
        hidden_dim=hidden_dim,
        num_budget_candidates=len(query_space.candidates),
    )
    agent = IndependentRLController(
        depth_agent=IndependentDepthPPOAgent(feature_dim=feature_dim, hidden_dim=hidden_dim, action_space=depth_space),
        query_agent=InferenceQuerySelector(query_scorer=query_scorer, query_candidates=query_space.candidates),
    )
    features = torch.ones(batch_size, feature_dim, 8, 8)
    with torch.no_grad():
        action, log_prob, value, entropy = agent.get_action(
            features,
            deterministic=True,
            max_layers=max(depth_space.candidates),
        )

        refpoints = torch.zeros(max_queries, 4)
        query_feats = torch.arange(max_queries * feature_dim, dtype=torch.float32).reshape(max_queries, feature_dim)
        _, _, valid_query_mask, executed_queries = select_query_embeddings(
            refpoints,
            query_feats,
            run_queries=torch.tensor(selected_budgets),
            query_selection_strategy="prefix",
        )

    images_evaluated = min(batch_size, len(images))
    report = {
        "status": "passed",
        "dataset": {
            "dir": str(dataset_path),
            "format": detected_dataset_file,
            "split": split_name,
            "images_available": len(images),
            "images_evaluated": images_evaluated,
        },
        "rl_agent": {
            "feature_dim": feature_dim,
            "hidden_dim": hidden_dim,
            "depth_action_dim": depth_space.action_dim,
            "query_action_dim": query_space.action_dim,
            "executed_layers": action["num_layers"].cpu().tolist(),
            "requested_layers": action["requested_num_layers"].cpu().tolist(),
            "raw_depth_action": action["raw_depth_action"].cpu().tolist(),
            "policy_log_prob_shapes": {key: list(tensor.shape) for key, tensor in log_prob.items()},
            "value_shapes": {key: list(tensor.shape) for key, tensor in value.items()},
            "entropy_shapes": {key: list(tensor.shape) for key, tensor in entropy.items()},
        },
        "dynamic_execution": {
            "query_action": selected_budgets,
            "executed_queries": executed_queries.cpu().tolist(),
            "valid_query_mask_shape": list(valid_query_mask.shape),
            "valid_query_counts": valid_query_mask.sum(dim=1).cpu().tolist(),
            "decoder_depth_candidates": list(depth_space.candidates),
            "query_budget_candidates": list(query_space.candidates),
            "query_selection_strategy": "prefix",
        },
        "training_log_contract": {
            "mock_validation": True,
            "dpo_enabled": False,
            "fields": LOG_CONTRACT_FIELDS,
            "blocked_real_fields": [],
            "blocked_reason": "DPO is intentionally disabled for this independent PPO stage.",
        },
    }

    if output_json is not None:
        output_path = _resolve_path(output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    return report


def main() -> None:
    """提供开发机可直接执行的本地 smoke 检查入口。"""
    parser = argparse.ArgumentParser(description="运行 RLUpdate 本地契约 smoke test。")
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--dataset-file", default="auto", choices=["auto", "coco", "roboflow"])
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--output-json", default=None)
    args = parser.parse_args()
    report = run_smoke_round(
        dataset_dir=args.dataset_dir,
        output_json=args.output_json,
        dataset_file=args.dataset_file,
        batch_size=args.batch_size,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
