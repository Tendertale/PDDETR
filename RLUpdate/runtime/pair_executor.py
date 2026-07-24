"""ActionCatalog Pair 与检测器之间的窄执行边界。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from RLUpdate.catalog.models import PairKey
from rfdetr.models.decoder_execution import DecoderExecution


@dataclass
class DetectorPairExecutor:
    """执行一个 PairKey，不泄露控制器或 batch 重分组逻辑。"""

    model: Any

    def execute(
        self,
        samples: Any,
        pair: PairKey,
        targets: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """把 Pair 转成 `DecoderExecution` 后执行一次单图检测器前向。"""
        tensors = getattr(samples, "tensors", None)
        if tensors is None or not hasattr(tensors, "shape"):
            raise ValueError("samples must expose a tensors batch")
        batch_size = int(tensors.shape[0])
        if batch_size != 1:
            raise ValueError(f"DetectorPairExecutor requires batch_size=1, got {batch_size}")
        execution = DecoderExecution(depth=pair.depth, query=pair.query)
        return self.model(samples, targets=targets, decoder_execution=execution)
