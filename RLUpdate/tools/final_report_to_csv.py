#!/usr/bin/env python3
"""将 RLUpdate final_report.json 精简转换为 CSV。"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Iterable


RECORDS = (
    ("baseline", "baseline_reference"),
    ("latency_best", "best_latency_record"),
    ("map_best", "best_map50_record"),
)

FIELDNAMES = (
    "record",
    "epoch",
    "map50",
    "map50_95",
    "fps",
    "latency_ms",
    "latency_p95_ms",
)


def _format_scaled_metric(value: Any) -> str:
    if value is None:
        return ""
    return f"{float(value) * 100.0:.4f}"


def _format_scaled_metric_delta(value: Any, baseline: Any) -> str:
    if value is None:
        return ""
    current = float(value) * 100.0
    if baseline is None:
        return f"{current:.4f}"
    delta = current - float(baseline) * 100.0
    return f"{current:.4f}({delta:+.4f})"


def _format_metric(value: Any, digits: int = 4) -> str:
    if value is None:
        return ""
    return f"{float(value):.{digits}f}"


def _format_metric_delta(value: Any, baseline: Any, digits: int = 4) -> str:
    if value is None:
        return ""
    current = float(value)
    if baseline is None:
        return f"{current:.{digits}f}"
    delta = current - float(baseline)
    return f"{current:.{digits}f}({delta:+.{digits}f})"


def _iter_report_paths(input_path: Path) -> Iterable[Path]:
    if input_path.is_file():
        yield input_path
        return
    if not input_path.is_dir():
        raise FileNotFoundError(f"输入路径不存在: {input_path}")
    yield from sorted(input_path.rglob("final_report.json"))


def _row_from_record(
    report_path: Path,
    record_name: str,
    record: dict[str, Any],
    baseline: dict[str, Any] | None,
) -> dict[str, str]:
    epoch = "baseline" if record_name == "baseline" else str(record.get("epoch", ""))
    compare_baseline = None if record_name == "baseline" else baseline
    return {
        "record": record_name,
        "epoch": epoch,
        "map50": _format_scaled_metric_delta(
            record.get("map_50"),
            compare_baseline.get("map_50") if compare_baseline else None,
        ),
        "map50_95": _format_scaled_metric_delta(
            record.get("map_50_95"),
            compare_baseline.get("map_50_95") if compare_baseline else None,
        ),
        "fps": _format_metric_delta(
            record.get("fps"),
            compare_baseline.get("fps") if compare_baseline else None,
            digits=1,
        ),
        "latency_ms": _format_metric_delta(
            record.get("latency_ms_mean"),
            compare_baseline.get("latency_ms_mean") if compare_baseline else None,
        ),
        "latency_p95_ms": _format_metric_delta(
            record.get("latency_ms_p95"),
            compare_baseline.get("latency_ms_p95") if compare_baseline else None,
        ),
    }


def convert_reports(input_path: Path, output_path: Path) -> int:
    rows: list[dict[str, str]] = []
    for report_path in _iter_report_paths(input_path):
        with report_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        baseline = payload.get("baseline_reference")
        baseline_record = baseline if isinstance(baseline, dict) else None
        for record_name, key in RECORDS:
            record = payload.get(key)
            if isinstance(record, dict):
                rows.append(_row_from_record(report_path, record_name, record, baseline_record))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert RLUpdate final_report.json to compact CSV.")
    parser.add_argument("input", type=Path, help="final_report.json 文件，或包含多个 final_report.json 的目录")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="输出 CSV 路径。默认: 输入文件同目录或输入目录下的 summary.csv",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = args.input.expanduser().resolve()
    if args.output is not None:
        output_path = args.output.expanduser().resolve()
    elif input_path.is_file():
        output_path = input_path.with_name("summary.csv")
    else:
        output_path = input_path / "summary.csv"
    row_count = convert_reports(input_path, output_path)
    print(f"wrote {row_count} rows to {output_path}")


if __name__ == "__main__":
    main()
