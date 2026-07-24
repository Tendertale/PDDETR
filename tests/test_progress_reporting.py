from __future__ import annotations

from RLUpdate.progress_reporting import BatchProgressReporter, format_result_table


class _Logger:
    def __init__(self) -> None:
        self.messages: list[str] = []

    def info(self, message: str, *args) -> None:
        self.messages.append(message % args if args else message)


def test_reporter_logs_complete_grouped_batch_status() -> None:
    timestamps = iter((0.0, 0.1, 0.5, 0.6, 1.0))
    logger = _Logger()
    reporter = BatchProgressReporter("TierPPO", print_freq=1, logger=logger, clock=lambda: next(timestamps))
    reporter.start_epoch(1, 2, 1)
    started, data_time = reporter.begin_batch()
    reporter.finish_batch(
        step=1,
        started_at=started,
        data_time=data_time,
        losses={"total": 2.0, "classification": 0.7, "bbox": 0.9, "giou": 0.4},
        optimizer={"learning_rate": 3e-4, "gradient_norm": 0.8},
        dynamic={"depth": 3, "queries": 192},
    )
    message = logger.messages[-1]
    for expected in ("epoch=1/2", "loss total=", "classification=", "optim learning_rate=", "perf iter_s=", "vram device=cpu", "routing depth="):
        assert expected in message


def test_result_table_has_stable_columns() -> None:
    table = format_result_table("Epoch 1 summary", {"reward": "0.42", "depth_mean": "2.5"})
    assert "Epoch 1 summary" in table
    assert "| metric" in table
    assert "reward" in table
