"""检测器原生的固定解码器调用值对象。

该对象只表达一次前向所需的 ``(D,Q)``，让训练、评估、标定和部署共享同一解码
执行入口，而不把策略、设备或实验状态耦合进检测器。
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DecoderExecution:
    """为一次固定 Pair 前向唯一选择一个深度/查询数 Pair。

    路由模式、设备信息、Catalog 和 PPO 状态刻意留在检测器外部。值对象保持很小，
    才能确保标定得到的 Pair 在训练、评估、标定与部署中走同一模型接口。
    """

    depth: int
    query: int

    def __post_init__(self) -> None:
        if isinstance(self.depth, bool) or not isinstance(self.depth, int) or self.depth < 1:
            raise ValueError("depth must be a positive integer")
        if isinstance(self.query, bool) or not isinstance(self.query, int) or self.query < 1:
            raise ValueError("query must be a positive integer")

    def validate(self, max_depth: int, max_query: int, batch_size: int) -> None:
        """验证 Pair 与当前检测器容量及合法正整数批次大小一致。

        显式传入同一固定 Pair 时整批共享 `(depth, query)`，支持 `batch_size >= 1`；
        按图像独立选择的动态路由仍由 `pair_controller` 边界约束为 `batch_size=1`。
        """
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError(
                f"DecoderExecution requires a positive integer batch_size, got {batch_size}"
            )
        if self.depth > max_depth:
            raise ValueError(f"depth must be in [1, {max_depth}], got {self.depth}")
        if self.query > max_query:
            raise ValueError(f"query must be in [1, {max_query}], got {self.query}")
