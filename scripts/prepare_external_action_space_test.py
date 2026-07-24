"""为外部 action_space.json v1 生成一次性的稀疏 Pair 测试设置。

该脚本不运行 COCO，也不转换为 ActionCatalog；它只冻结本次要测试的原始 Pair、权重
与数据集身份。完整评估应在有 CUDA 的目标实验环境中按该设置执行。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from RLUpdate.external_action_space import (
    build_one_off_pair_test_settings,
    build_sparse_pair_test_plan,
    load_external_action_space_v1,
)
from RLUpdate.src.modeling import get_model_spec


def build_parser() -> argparse.ArgumentParser:
    """声明外部动作空间、权重和 COCO 根目录，避免从环境变量猜测输入。"""

    parser = argparse.ArgumentParser(
        description="Create a file-specific sparse Pair test setting from action_space.json v1."
    )
    parser.add_argument("--action-space", required=True)
    parser.add_argument("--detector", required=True)
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument(
        "--profile",
        action="append",
        choices=("all", "strict", "balanced", "aggressive"),
        help="Repeat to select profiles; omit for the sparse union of all profiles.",
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    """验证文件与模型容量后写出可由 GPU 测试任务使用的一次性设置。"""

    args = build_parser().parse_args(argv)
    action_space = load_external_action_space_v1(args.action_space)
    profiles = tuple(args.profile) if args.profile else ("all",)
    plan = build_sparse_pair_test_plan(action_space, profiles=profiles)
    model_config = get_model_spec(action_space.model_size).config_cls()()
    settings = build_one_off_pair_test_settings(
        plan,
        detector_path=args.detector,
        dataset_dir=args.dataset_dir,
        max_depth=int(model_config.dec_layers),
        max_query=int(model_config.num_queries),
    )
    output = Path(args.output).expanduser().resolve()
    if output.exists() and not args.overwrite:
        raise FileExistsError(f"output already exists: {output}; pass --overwrite to replace it")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(settings, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(output),
                "model_size": action_space.model_size,
                "profiles": list(plan.profile_names),
                "pair_count": len(plan.pairs),
                "detector_sha256": settings["detector"]["sha256"],
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
