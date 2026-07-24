"""检测器原生的固定解码器调用值对象。

该对象只表达一次前向所需的 ``(D,Q)``，让训练、评估、标定和部署共享同一解码
执行入口，而不把策略、设备或实验状态耦合进检测器。
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DecoderExecution:
    """为一次 batch-size=1 前向唯一选择一个深度/查询数 Pair。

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
        """验证 Pair 与当前检测器容量和单图像执行约束一致。

        固定 batch-size=1 是实验口径的一部分：每张图对应一个 Pair，避免在 batch
        内重新分配样本后产生额外调度开销并改变设备延迟含义。
        """
        if batch_size != 1:
            raise ValueError(
                f"calibrated Pair decoder execution requires batch_size=1, got {batch_size}"
            )
        if self.depth > max_depth:
            raise ValueError(f"depth must be in [1, {max_depth}], got {self.depth}")
        if self.query > max_query:
            raise ValueError(f"query must be in [1, {max_query}], got {self.query}")
