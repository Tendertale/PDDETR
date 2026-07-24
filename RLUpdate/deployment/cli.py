"""在目标设备上校验并打开标定部署 bundle 的命令行入口。"""

from __future__ import annotations

import argparse
import json

from RLUpdate.deployment.session import TierInferenceSession


def build_parser() -> argparse.ArgumentParser:
    """只接收 Manifest 与设备；图像 I/O 保持在应用层。"""
    parser = argparse.ArgumentParser(
        description="Validate a batch-size-one calibrated PMDETR deployment bundle."
    )
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--device", default="cuda")
    return parser


def main(argv: list[str] | None = None) -> int:
    """加载 bundle 并输出身份摘要，验证后立即关闭 Session。"""
    args = build_parser().parse_args(argv)
    session = TierInferenceSession(args.manifest, device=args.device)
    try:
        print(
            json.dumps(
                {
                    "status": "validated",
                    "route": session.manifest.route,
                    "precision": session.manifest.precision,
                    "batch_size": session.manifest.batch_size,
                    "catalog_hash": session.catalog.catalog_hash,
                },
                ensure_ascii=False,
            )
        )
    finally:
        session.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["build_parser", "main"]
