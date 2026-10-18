"""Independent, threshold-driven verdict for Encoder-only pruning candidates.

This module consumes measured values. It does not load weights, run inference,
choose pruning indices, or infer missing acceptance thresholds.
"""

from collections.abc import Mapping, Sequence
from math import isfinite


def evaluate_encoder_candidate(
    *,
    reference_parameters: int,
    candidate_parameters: int,
    reference_macs: int,
    candidate_macs: int,
    output_differences: Sequence[Mapping[str, float]],
    min_parameters_removed: int | None,
    min_macs_removed: int | None,
    output_limits: Mapping[str, float] | None,
) -> dict[str, object]:
    """Return PASS, FAIL or NOT_EVALUABLE with each threshold and actual value.

    ``output_limits`` may include upper limits for ``mae``, ``nrmse`` and
    ``max_abs`` and a lower limit for ``cosine``. A limit applies to every
    supplied Encoder output. The caller must separately identify the reference
    checkpoint, comparison tap, fixed inputs and compute coverage.
    """
    for name, value in (
        ("reference_parameters", reference_parameters),
        ("candidate_parameters", candidate_parameters),
        ("reference_macs", reference_macs),
        ("candidate_macs", candidate_macs),
    ):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    parameter_change = reference_parameters - candidate_parameters
    mac_change = reference_macs - candidate_macs
    actual = {
        "parameters_removed": parameter_change,
        "parameter_reduction_fraction": parameter_change / reference_parameters,
        "macs_removed": mac_change,
        "mac_reduction_fraction": mac_change / reference_macs,
    }
    missing = []
    if min_parameters_removed is None:
        missing.append("min_parameters_removed")
    if min_macs_removed is None:
        missing.append("min_macs_removed")
    if not output_limits:
        missing.append("output_limits")
    if not output_differences:
        missing.append("output_differences")
    if missing:
        return {"status": "NOT_EVALUABLE", "actual": actual, "missing": missing}

    if min_parameters_removed < 0 or min_macs_removed < 0:
        raise ValueError("Reduction thresholds must be non-negative")
    supported = {"mae", "nrmse", "max_abs", "cosine"}
    if set(output_limits) - supported:
        raise ValueError(f"Unsupported output metric: {set(output_limits) - supported}")
    if any(not isfinite(float(limit)) for limit in output_limits.values()):
        raise ValueError("Output limits must be finite")

    checks = [
        {"metric": "parameters_removed", "actual": parameter_change,
         "limit": min_parameters_removed, "pass": parameter_change >= min_parameters_removed},
        {"metric": "macs_removed", "actual": mac_change,
         "limit": min_macs_removed, "pass": mac_change >= min_macs_removed},
    ]
    for output_index, row in enumerate(output_differences):
        for metric, limit in output_limits.items():
            if metric not in row or not isfinite(float(row[metric])):
                return {"status": "NOT_EVALUABLE", "actual": actual,
                        "missing": [f"output[{output_index}].{metric}"]}
            value = float(row[metric])
            checks.append({
                "metric": f"output[{output_index}].{metric}", "actual": value,
                "limit": limit, "pass": value >= limit if metric == "cosine" else value <= limit,
            })
    return {"status": "PASS" if all(row["pass"] for row in checks) else "FAIL",
            "actual": actual, "checks": checks}
