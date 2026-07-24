from RLUpdate.deployment.cli import build_parser


def test_deployment_cli_exposes_bundle_validation_boundary() -> None:
    args = build_parser().parse_args(["--manifest", "bundle.json", "--device", "cpu"])

    assert args.manifest == "bundle.json"
    assert args.device == "cpu"
