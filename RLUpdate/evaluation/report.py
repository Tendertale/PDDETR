"""严格区分 Catalog 诊断延迟与实测端到端延迟的评估报告。"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Mapping


@dataclass(frozen=True)
class TierEvaluationReport:
    """一条确定性 route 的 COCO 指标、实测延迟和 Pair 分布快照。"""
    detector_artifact_hash: str
    router_artifact_hash: str
    catalog_hash: str
    route: str
    precision: str
    num_images: int
    coco_ap: float
    coco_ap50: float
    coco_ap75: float
    measured_end_to_end_latency_p50_ms: float
    measured_end_to_end_latency_p95_ms: float
    measured_end_to_end_fps: float
    catalog_pair_latency_weighted_p50_ms: float
    tier_distribution: Mapping[str, int]
    pair_distribution: Mapping[str, int]
    fallback_rate: float

    def __post_init__(self) -> None:
        for field_name in (
            "detector_artifact_hash",
            "router_artifact_hash",
            "catalog_hash",
            "route",
            "precision",
        ):
            if not isinstance(getattr(self, field_name), str) or not getattr(self, field_name):
                raise ValueError(f"{field_name} must be nonempty")
        if int(self.num_images) < 1:
            raise ValueError("num_images must be positive")
        for field_name in (
            "coco_ap",
            "coco_ap50",
            "coco_ap75",
            "measured_end_to_end_latency_p50_ms",
            "measured_end_to_end_latency_p95_ms",
            "measured_end_to_end_fps",
            "catalog_pair_latency_weighted_p50_ms",
            "fallback_rate",
        ):
            value = float(getattr(self, field_name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{field_name} must be finite and nonnegative")

    def as_dict(self) -> dict[str, object]:
        """转为稳定、可写入 JSON 的字典，并排序分布字段。"""
        payload = asdict(self)
        payload["tier_distribution"] = dict(sorted(self.tier_distribution.items()))
        payload["pair_distribution"] = dict(sorted(self.pair_distribution.items()))
        return payload

    def save(self, path: str | Path) -> Path:
        """将评估报告写入指定位置；不修改任何模型或 Router 工件。"""
        output = Path(path).expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(self.as_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        return output


__all__ = ["TierEvaluationReport"]
