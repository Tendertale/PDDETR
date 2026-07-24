"""外部稀疏 Pair 质量测试的实时终端汇总输出。"""

from __future__ import annotations


METRIC_DECIMAL_PLACES = 3
ELAPSED_SECONDS_DECIMAL_PLACES = 1
RESULT_PREFIX = "[result] external-action-space"


def format_pair_completion_line(
    *,
    pair_id: str,
    completed_pairs: int,
    total_pairs: int,
    ap: float,
    ap50: float,
    ap75: float,
    pair_elapsed_sec: float,
    source_profiles: str,
) -> str:
    """生成每个 Pair 完成后立即输出的一行稳定摘要。

    COCO 的完整十二项指标仍保留在原始日志与 CSV 中；这行只保留研究中最常
    观察的 AP、AP50、AP75。固定为单行是为了让终端 tail 和自动化日志工具无需
    解析 COCOeval 的多行表格即可追踪 36 个稀疏 Pair 的完成情况。
    """

    return (
        f"{RESULT_PREFIX} pair={pair_id} completed={completed_pairs}/{total_pairs} "
        f"ap={ap:.{METRIC_DECIMAL_PLACES}f} "
        f"ap50={ap50:.{METRIC_DECIMAL_PLACES}f} "
        f"ap75={ap75:.{METRIC_DECIMAL_PLACES}f} "
        f"pair_elapsed={pair_elapsed_sec:.{ELAPSED_SECONDS_DECIMAL_PLACES}f}s "
        f"profiles={source_profiles}"
    )
