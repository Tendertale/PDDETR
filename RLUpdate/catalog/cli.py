"""从一张质量表和一张设备延迟表构建 ActionCatalog 的命令行入口。"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

from .builder import (
    DEFAULT_AP_EPSILON,
    DEFAULT_JUMP_ABS_DELTA_MS,
    DEFAULT_JUMP_MIN_SAVE_MS,
    DEFAULT_LATENCY_RATIO,
    DEFAULT_QUERY_JUMP_RATIO,
    DEFAULT_ROUTE_CONFIGS,
    build_action_catalog,
)
from .models import ObjectiveRoute
from .serialization import (
    load_latency_table,
    load_quality_table,
    save_action_catalog,
)


def _build_command(args: argparse.Namespace) -> int:
    output = Path(args.output).expanduser().resolve()
    if output.exists() and not args.overwrite:
        raise FileExistsError(f"output already exists: {output}. Use --overwrite to replace it.")
    route_configs = {
        ObjectiveRoute.ACCURACY: replace(
            DEFAULT_ROUTE_CONFIGS[ObjectiveRoute.ACCURACY],
            max_ap_drop=args.accuracy_max_ap_drop,
        ),
        ObjectiveRoute.BALANCED: replace(
            DEFAULT_ROUTE_CONFIGS[ObjectiveRoute.BALANCED],
            max_ap_drop=args.balanced_max_ap_drop,
        ),
        ObjectiveRoute.LATENCY: replace(
            DEFAULT_ROUTE_CONFIGS[ObjectiveRoute.LATENCY],
            max_ap_drop=args.latency_max_ap_drop,
        ),
    }
    catalog = build_action_catalog(
        load_quality_table(args.quality_table),
        load_latency_table(args.latency_table),
        route_configs=route_configs,
        ap_epsilon=args.ap_epsilon,
        latency_ratio=args.latency_ratio,
        jump_latency_ratio=args.jump_latency_ratio,
        jump_abs_delta_ms=args.jump_abs_delta_ms,
        jump_min_save_ms=args.jump_min_save_ms,
    )
    saved = save_action_catalog(catalog, output)
    print(
        json.dumps(
            {
                "output": str(saved),
                "pair_count": len(catalog.pairs),
                "routes": {route.value: list(mapping.pair_ids_by_tier) for route, mapping in catalog.routes.items()},
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    """声明 Catalog 构建参数；阈值显式暴露以便实验报告复现。"""
    parser = argparse.ArgumentParser(description="Build a target-device PMDETR ActionCatalog.")
    subcommands = parser.add_subparsers(dest="command", required=True)
    build = subcommands.add_parser("build", help="join a QualityTable and LatencyTable")
    build.add_argument("--quality-table", required=True)
    build.add_argument("--latency-table", required=True)
    build.add_argument("--output", required=True)
    build.add_argument("--accuracy-max-ap-drop", type=float, default=0.005)
    build.add_argument("--balanced-max-ap-drop", type=float, default=0.010)
    build.add_argument("--latency-max-ap-drop", type=float, default=0.030)
    build.add_argument("--ap-epsilon", type=float, default=DEFAULT_AP_EPSILON)
    build.add_argument("--latency-ratio", type=float, default=DEFAULT_LATENCY_RATIO)
    build.add_argument("--jump-latency-ratio", type=float, default=DEFAULT_QUERY_JUMP_RATIO)
    build.add_argument("--jump-abs-delta-ms", type=float, default=DEFAULT_JUMP_ABS_DELTA_MS)
    build.add_argument("--jump-min-save-ms", type=float, default=DEFAULT_JUMP_MIN_SAVE_MS)
    build.add_argument("--overwrite", action="store_true")
    build.set_defaults(handler=_build_command)
    return parser


def main(argv: list[str] | None = None) -> int:
    """解析命令并执行单次 Catalog 构建，不隐式重跑任何标定。"""
    args = build_parser().parse_args(argv)
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
