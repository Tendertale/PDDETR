"""Terminal checks using the real 12-layer DINOv2 Small architecture only.

Random weights and 64x64 diagnostic inputs verify mechanisms, not COCO quality.
"""

import copy
import io
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import pytest
import torch
from PIL import Image

from rfdetr.config import RFDETRMediumConfig
from rfdetr.main import populate_args
from rfdetr.models import build_model, build_criterion_and_postprocessors
from rfdetr.models.backbone.dinov2 import DinoV2
from rfdetr.models.backbone.encoder_motivation import (
    SCORING_PROTOCOL, candidate_gate, finite_budget_search, parameter_accounting, percentile,
    plan_from_width_counts,
    select_candidate, summarize_outputs, validate_budget, validate_fixed_head_plan,
)
from rfdetr.models.backbone.encoder_pruning import count_encoder_parameters, plan_from_ledger, prune_encoder
from rfdetr.models.backbone.encoder_scores import nvit_style_group_scores
from run_encoder_motivation import (
    average_ranks, calibrate, compare_latency_rounds, crossed_orders, deleted_index_structure,
    full_latency, latency_winner_decision, make_plan, spearman_rank,
    measure_ap, plan_pool, plan_width_counts, round_samples, student_t_df2_interval, uniform_plan,
)
from run_encoder_pruning_probe import dataset, gradient_scores, paired_latency


@pytest.fixture(scope="module")
def small():
    original_threads = torch.get_num_threads()
    torch.set_num_threads(2)
    torch.manual_seed(0)
    wrapper = DinoV2(shape=(64, 64), size="small", out_feature_indexes=[3, 6, 9, 12],
                     load_dinov2_weights=False, patch_size=16, num_windows=2,
                     positional_encoding_size=36)
    model = wrapper.encoder.eval()
    assert model.config.hidden_size == 384 and len(model.encoder.layer) == 12
    yield model
    torch.set_num_threads(original_threads)


def test_nvit_method23_scoring_sources_and_scaling(small):
    layer = copy.deepcopy(small.encoder.layer[0])
    for parameter in layer.parameters():
        parameter.grad = torch.ones_like(parameter)
    attention = layer.attention.attention
    attention.key.weight.grad.fill_(1000)
    attention.key.bias.grad.fill_(1000)
    scores = nvit_style_group_scores(layer)
    q = (attention.query.weight.sum(1) + attention.query.bias).reshape(6, 64)
    v = (attention.value.weight.sum(1) + attention.value.bias).reshape(6, 64)
    mlp = layer.mlp.fc1.weight.sum(1) + layer.mlp.fc1.bias
    torch.testing.assert_close(scores["qk"], (q / 2).square())
    torch.testing.assert_close(scores["v"], (v / 2).square())
    torch.testing.assert_close(scores["mlp"], mlp.square())
    layer.mlp.fc2.weight.grad.fill_(10000)
    layer.attention.output.dense.weight.grad.fill_(10000)
    changed = nvit_style_group_scores(layer)
    assert torch.equal(changed["mlp"], scores["mlp"])
    assert torch.equal(changed["v"], scores["v"])


def test_fixed_head_independent_widths_ledger_and_serialized_rebuild(small):
    plan = {0: {"qk": [list(range(8, 64)) for _ in range(6)],
                "v": [list(range(4, 64)) for _ in range(6)], "mlp": list(range(1, 1536))}}
    validate_fixed_head_plan(small, plan)
    before = count_encoder_parameters(small)
    candidate = copy.deepcopy(small).eval()
    ledger = prune_encoder(candidate, plan)
    settled = parameter_accounting(small, candidate, ledger)
    assert settled["components"] == {"mlp": 769, "qk": 8 * 4620, "v": 4 * 4614}
    assert settled["parameters_removed"] == 769 + 8 * 4620 + 4 * 4614
    assert settled["q_eff"] == pytest.approx((8 * 4620) / (8 * 4620 + 4 * 4614))
    assert ledger[0]["keep_heads"] == list(range(6))
    assert candidate.encoder.layer[0].attention.attention.qk_head_size == 56
    assert candidate.encoder.layer[0].attention.attention.value_head_size == 60
    assert count_encoder_parameters(small) == before
    buffer = io.BytesIO()
    torch.save({"state_dict": candidate.state_dict(), "ledger": ledger}, buffer)
    buffer.seek(0)
    checkpoint = torch.load(buffer, map_location="cpu", weights_only=True)
    restored = copy.deepcopy(small).eval()
    prune_encoder(restored, plan_from_ledger(checkpoint["ledger"]))
    restored.load_state_dict(checkpoint["state_dict"], strict=True)
    tensor = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        original, actual, rebuilt = small(tensor)[0], candidate(tensor)[0], restored(tensor)[0]
    assert len(actual) == 4
    for ref, value, reload in zip(original, actual, rebuilt):
        assert ref.shape == value.shape == reload.shape
        assert value.shape[1] == 384
        assert torch.equal(value, reload)
    timing = paired_latency(small, candidate, [tensor[0]], torch.device("cpu"), warmup=0, pairs=2)
    assert timing["candidate_mean_ms"] == pytest.approx(sum(timing["candidate_ms"]) / 2)
    assert timing["candidate_p50_ms"] > 0
    with torch.no_grad():
        candidate.encoder.layer[0].attention.attention.key.weight[0, 0] += 1
    with pytest.raises(ValueError, match="Weight mapping"):
        parameter_accounting(small, candidate, ledger)


def test_qk_only_and_v_only_do_not_change_the_other_width(small):
    for kind in ("qk", "v"):
        plan = {0: {kind: [list(range(63)) for _ in range(6)]}}
        validate_fixed_head_plan(small, plan)
        candidate = copy.deepcopy(small)
        ledger = prune_encoder(candidate, plan)
        accounting = parameter_accounting(small, candidate, ledger)
        attention = candidate.encoder.layer[0].attention.attention
        assert attention.num_attention_heads == 6
        assert attention.qk_head_size == (63 if kind == "qk" else 64)
        assert attention.value_head_size == (63 if kind == "v" else 64)
        assert accounting["parameters_removed"] == (4620 if kind == "qk" else 4614)
        assert accounting["q_eff"] == (1 if kind == "qk" else 0)


def test_reject_head_changes_illegal_indices_and_width_limits(small):
    illegal = [
        {0: {"heads": [0, 1, 2, 3, 4]}}, {0: {"heads": [1, 0, 2, 3, 4, 5]}},
        {0: {"qk": [list(range(31)) for _ in range(6)]}},
        {0: {"v": [[0, 0] for _ in range(6)]}},
        {0: {"mlp": list(range(1151))}}, {0: {"mlp": [1536]}},
        {12: {"mlp": [0]}}, {0: {"unknown": []}},
    ]
    for plan in illegal:
        with pytest.raises(ValueError):
            validate_fixed_head_plan(small, plan)
    validate_fixed_head_plan(small, {0: {"qk": [list(range(32)) for _ in range(6)], "mlp": list(range(1152))}})


def test_approved_pool_is_finite_and_uses_legal_small_plans(small):
    gradient = [{"mlp": torch.arange(1536, dtype=torch.float32)} for _ in range(12)]
    attention = [torch.arange(64, dtype=torch.float32).repeat(6, 1) for _ in range(12)]
    pool, aliases = plan_pool(small, gradient, attention, attention, round(count_encoder_parameters(small) * .10))
    assert len(pool) <= 15
    labels = {row[0] for row in pool} | set(aliases)
    assert {"reference", "mlp_low", "mlp_high", "qk_low", "qk_high", "v_low", "v_high",
            "qk_only_56", "v_only_60", "unequal_56_60", "p000", "p025", "p050", "p075", "p100"} <= labels
    for _, plan, _ in pool:
        validate_fixed_head_plan(small, plan)


def test_finite_budget_search_is_deterministic_bounded_and_uses_actual_parameter_costs(small):
    gradient = [{"mlp": torch.ones(1536)} for _ in range(12)]
    attention = [torch.ones(6, 64) for _ in range(12)]
    target, tolerance = 50000, 4620
    first = finite_budget_search(small, gradient, attention, attention, target, tolerance)
    second = finite_budget_search(small, gradient, attention, attention, target, tolerance)
    assert first["status"] == "FOUND" and 1 <= len(first["plans"]) <= 3
    assert [(row["width_counts"], row["parameters_removed"]) for row in first["plans"]] == [
        (row["width_counts"], row["parameters_removed"]) for row in second["plans"]]
    for row in first["plans"]:
        assert target - tolerance <= row["parameters_removed"] <= target + tolerance
        validate_fixed_head_plan(small, row["plan"])
        candidate = copy.deepcopy(small)
        ledger = prune_encoder(candidate, row["plan"])
        actual = parameter_accounting(small, candidate, ledger)["parameters_removed"]
        assert actual == row["parameters_removed"]
    impossible = finite_budget_search(small, gradient, attention, attention, 1, 0)
    assert impossible["status"] == "NOT_FOUND" and impossible["plans"] == []


def test_width_count_builder_and_uniform_p050_match_component_removals(small):
    gradient = [{"mlp": torch.arange(1536, dtype=torch.float32)} for _ in range(12)]
    attention = [torch.arange(64, dtype=torch.float32).repeat(6, 1) for _ in range(12)]
    target = round(count_encoder_parameters(small) * .01)
    fixed, _ = make_plan(small, gradient, attention, attention, target, .5)
    uniform = uniform_plan(small, gradient, attention, attention, fixed)
    fixed_counts = plan_width_counts(small, fixed)
    uniform_counts = plan_width_counts(small, uniform)
    for kind in ("mlp", "qk", "v"):
        assert sum(row[kind] for row in uniform_counts) == sum(row[kind] for row in fixed_counts)
        assert max(row[kind] for row in uniform_counts) - min(row[kind] for row in uniform_counts) <= 1
    counts = [{"mlp": 1 if index == 0 else 0, "qk": 1 if index == 1 else 0,
               "v": 2 if index == 2 else 0} for index in range(12)]
    independent = plan_from_width_counts(small, gradient, attention, attention, counts)
    validate_fixed_head_plan(small, independent)
    candidate = copy.deepcopy(small)
    ledger = prune_encoder(candidate, independent)
    assert parameter_accounting(small, candidate, ledger)["components"] == {
        "mlp": 769, "qk": 4620, "v": 2 * 4614}


def test_score_stability_rank_and_deleted_index_summaries():
    assert spearman_rank([1, 2, 3, 4], [1, 2, 3, 4]) == pytest.approx(1.0)
    assert spearman_rank([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert spearman_rank([1, 1, 1], [1, 2, 3]) is None
    plan = {"0": {"mlp": list(range(1, 1536)),
                  "qk": [list(range(1, 64)) for _ in range(6)],
                  "v": [list(range(2, 64)) for _ in range(6)]}}
    removed, counts = deleted_index_structure({"plan": plan})
    assert len(removed["mlp"]) == 1
    assert len(removed["qk"]) == 6 and len(removed["v"]) == 12
    assert counts[0]["mlp"] == 1 and counts[0]["qk_per_head"] == [1] * 6
    assert counts[0]["v_per_head"] == [2] * 6


def test_formal_feature_gate_reads_evaluation_p95_not_training_diagnostic():
    row = {"encoder_param_reduction": 1000, "output_nrmse_p95": [9.0] * 4,
           "evaluation_output_nrmse_p95": [.1, .2, .3, .4]}
    assert candidate_gate(row, 1000, 0, [.1, .2, .3, .4],
                          metric_key="evaluation_output_nrmse_p95")["status"] == "ELIGIBLE"
    assert candidate_gate(row, 1000, 0, [.1, .2, .3, .4])["status"] == "REJECTED"


def test_crossed_orders_balance_positions_and_student_t_uses_three_rounds():
    variants = ["reference", "candidate_a", "candidate_b"]
    orders = crossed_orders(variants, 500, seed=12)
    assert all(sorted(order) == sorted(variants) for order in orders)
    positions = {variant: [0, 0, 0] for variant in variants}
    for order in orders:
        for index, variant in enumerate(order):
            positions[variant][index] += 1
    assert all(max(counts) - min(counts) <= 1 for counts in positions.values())
    interval = student_t_df2_interval([-1.0, -.9, -1.1], comparison_count=3)
    assert interval["status"] == "EVALUABLE" and interval["n"] == 3 and interval["df"] == 2
    assert interval["unit"] == "independent_process_round" and interval["bonferroni_comparisons"] == 3
    assert student_t_df2_interval([1.0, 1.1, .9], comparison_count=1)["critical_t"] == pytest.approx(4.3026527297)


def test_latency_round_rejects_concurrency_and_missing_samples_and_ranks_by_round(tmp_path):
    variants = ["reference", "candidate"]
    payloads, parsed_rounds = [], []
    for round_index, delta in ((1, -1.0), (2, -.9), (3, -1.1)):
        image_ids = list(range(1, 501))
        forward_orders = crossed_orders(variants, len(image_ids), seed=round_index)
        full_orders = crossed_orders(variants, len(image_ids), seed=round_index + 10)
        forward, full = [], []
        for image_id, order in zip(image_ids, forward_orders):
            for order_index, variant in enumerate(order):
                forward.append({"image_id": image_id, "variant": variant, "order": order_index,
                                "elapsed_ms": 10.0 if variant == "reference" else 10.0 + delta})
        for image_id, order in zip(image_ids, full_orders):
            for order_index, variant in enumerate(order):
                full.append({"image_id": image_id, "variant": variant, "order": order_index,
                             "elapsed_ms": 20.0 if variant == "reference" else 20.0 + delta})
        payload = {"concurrency_status": "NO_OTHER_GPU_PROCESS_OBSERVED", "other_gpu_process_ids": [],
                   "variant_ids": variants, "image_ids": image_ids, "round": round_index,
                   "forward": forward, "full": full}
        path = tmp_path / f"round_{round_index}.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        loaded, parsed = round_samples(path, variants)
        payloads.append(loaded)
        parsed_rounds.append(parsed)
    result = compare_latency_rounds(payloads, parsed_rounds, variants, "forward")
    assert result["status"] == "UNIQUE_FASTEST" and result["unique_fastest"] == "candidate"
    assert result["pairwise_candidate_minus_candidate_ci"][0]["n"] == 3
    assert result["descriptive"]["candidate"]["all_rounds_p95_ms"] < result["descriptive"]["reference"]["all_rounds_p95_ms"]

    concurrent = {**payloads[0], "concurrency_status": "OTHER_GPU_PROCESS_OBSERVED", "other_gpu_process_ids": [123]}
    bad_path = tmp_path / "concurrent.json"
    bad_path.write_text(json.dumps(concurrent), encoding="utf-8")
    with pytest.raises(ValueError, match="Concurrent GPU work"):
        round_samples(bad_path, variants)
    missing = {**payloads[0], "forward": payloads[0]["forward"][:-1]}
    bad_path.write_text(json.dumps(missing), encoding="utf-8")
    with pytest.raises(ValueError, match="Incomplete forward samples"):
        round_samples(bad_path, variants)
    malformed_order = {**payloads[0], "forward": [dict(row) for row in payloads[0]["forward"]]}
    malformed_order["forward"][0]["order"] = 99
    bad_path.write_text(json.dumps(malformed_order), encoding="utf-8")
    with pytest.raises(ValueError, match="crossed order"):
        round_samples(bad_path, variants)


def test_export_requires_same_quality_eligible_winner_on_both_boundaries():
    budget = {"latency": {
        "forward": {"status": "UNIQUE_FASTEST", "unique_fastest": "candidate", "improved_vs_reference": True},
        "full": {"status": "UNIQUE_FASTEST", "unique_fastest": "candidate", "improved_vs_reference": True}},
        "quality_candidates": [{"candidate": "candidate", "quality_state": "QUALITY_ELIGIBLE"}]}
    assert latency_winner_decision(budget, "budget_1pct", "eps-v1")["status"] == "SELECTED"
    budget["latency"]["full"]["unique_fastest"] = "reference"
    assert latency_winner_decision(budget, "budget_1pct", "eps-v1")["selected_candidate"] is None


def test_four_output_p95_is_per_image_per_output_and_rejects_missingness():
    rows = [{"image_id": image, "output": output, "nrmse": value + output * .01, "cosine": .9}
            for image, value in ((1, .1), (2, .3)) for output in range(4)]
    outputs = summarize_outputs(rows)
    assert [row["nrmse_p95"] for row in outputs] == pytest.approx([.29, .30, .31, .32])
    assert percentile([.1, .3], 0) == .1 and percentile([.1, .3], 1) == .3
    for invalid in (rows[:-1], rows + [rows[0]], []):
        with pytest.raises(ValueError):
            summarize_outputs(invalid)
    for invalid in ([float("nan")], [float("inf")], []):
        with pytest.raises(ValueError):
            percentile(invalid, .95)


def test_budget_and_all_four_feature_boundaries_are_inclusive():
    row = {"candidate": "boundary", "encoder_param_reduction": 15000,
           "output_nrmse_p95": [.1, .2, .3, .4]}
    for removed in (10380, 15000, 19620):
        assert candidate_gate({**row, "encoder_param_reduction": removed}, 15000, 4620, [.1, .2, .3, .4])["status"] == "ELIGIBLE"
    assert candidate_gate({**row, "encoder_param_reduction": 19621}, 15000, 4620, [.1, .2, .3, .4])["status"] == "REJECTED"
    assert candidate_gate(row, 15000, 4620, [.1, .2, .29, .4])["status"] == "REJECTED"
    assert candidate_gate(row, 15000, 4620, None)["status"] == "NOT_EVALUABLE"
    for ratio in (0, 1, 1.5, -.1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            validate_budget(ratio, 4620)
    # Any per-run budget is accepted; unreachable high budgets are reported by the
    # candidate gate / finite search instead of being rejected at validation time.
    for ratio in (.10, .20, .30, .60):
        validate_budget(ratio, 4620)


def test_latency_selection_excludes_invalid_candidates_and_handles_empty_set():
    base = {"encoder_param_reduction": 15000, "output_nrmse_p95": [.1] * 4,
            "forward_mean_ms": 1, "forward_p50_ms": .8, "full_mean_ms": 100}
    rows = [{**base, "candidate": "valid"},
            {**base, "candidate": "tie_better_p50", "forward_p50_ms": .7},
            {**base, "candidate": "feature_bad", "output_nrmse_p95": [.1, .1, .2, .1], "forward_mean_ms": .01},
            {**base, "candidate": "budget_bad", "encoder_param_reduction": 1, "forward_mean_ms": .001},
            {**base, "candidate": "slower_forward_faster_full", "forward_mean_ms": 2, "full_mean_ms": 1}]
    selection = select_candidate(rows, 15000, 4620, [.1] * 4)
    assert selection["selected_candidate"] == "tie_better_p50"
    assert select_candidate(rows, 15000, 4620, [0] * 4)["status"] == "NO_ELIGIBLE_CANDIDATE"
    assert select_candidate(rows, 15000, 4620, None)["selected_candidate"] is None
    invalid = [{**base, "candidate": "missing_time", "forward_mean_ms": float("nan")}]
    assert select_candidate(invalid, 15000, 4620, [.1] * 4)["status"] == "NOT_EVALUABLE"


def test_joint_quality_contradiction_cannot_freeze_thresholds(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    info = {"scoring_protocol": SCORING_PROTOCOL, "resolution": 576, "precision": "FP32_TF32_disabled",
            "target_removed": 15000, "tolerance": 4620, "evaluation_image_ids": [1, 2],
            "selection_image_ids": [10, 11], "selection_split": "train2017", "evaluation_split": "val2017",
            "percentile": "linear_(n-1)*q"}
    (source / "run_info.json").write_text(json.dumps(info), encoding="utf-8")
    (source / "summary.json").write_text(json.dumps({"candidates": [
        {"candidate": "calibration", "evaluation_output_nrmse_p95": [.1, .2, .3, .4]},
        {"candidate": "joint", "evaluation_output_nrmse_p95": [.09, .19, .29, .39]}]}), encoding="utf-8")
    quality_files = []
    for label, drop in (("calibration", .1), ("joint", .8)):
        path = tmp_path / f"{label}.json"
        reference_ap, candidate_ap = 50., 50. - drop
        common = {"image_ids": [1, 2], "full_coco_val2017": False, "scale": "0-100", "max_dets": 100,
                  "split": "val2017", "sample_count": 2}
        path.write_text(json.dumps({"source_run": str(source.resolve()), "candidate": label,
            "scoring_protocol": SCORING_PROTOCOL, "recovery_state": "unrecovered", "input_resolution": 576,
            "precision": info["precision"], "fixed_decoder": True, "ap_drop_pp": reference_ap - candidate_ap,
            "reference": {**common, "metrics": {"AP": reference_ap}},
            "candidate_result": {**common, "metrics": {"AP": candidate_ap}}}), encoding="utf-8")
        quality_files.append(path)
    output = tmp_path / "calibration_output"
    output.mkdir()
    calibrate(SimpleNamespace(source_run=source, calibration_candidates=["calibration"], joint_candidates=["joint"],
                              quality_files=quality_files, freeze=True, protocol_id="software-case", output=output))
    result = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    assert result["frozen"] is False
    assert result["limits"] == [.1, .2, .3, .4]
    assert result["evidence_level"] == "SUBSET_CALIBRATION"
    malformed = json.loads(quality_files[0].read_text(encoding="utf-8"))
    malformed["ap_drop_pp"] = float("nan")
    quality_files[0].write_text(json.dumps(malformed), encoding="utf-8")
    with pytest.raises(ValueError, match="AP drop"):
        calibrate(SimpleNamespace(source_run=source, calibration_candidates=["calibration"], joint_candidates=["joint"],
                                 quality_files=quality_files, freeze=True, protocol_id="bad-record", output=output))


def test_real_small_detector_gradient_full_latency_and_coco_ap_entry(tmp_path, small):
    """Real unchanged Small/Decoder architecture; synthetic data is only an entry smoke test."""
    image_dir, annotations = tmp_path / "val2017", tmp_path / "annotations"
    image_dir.mkdir()
    annotations.mkdir()
    Image.new("RGB", (64, 64), (50, 80, 110)).save(image_dir / "fixture.png")
    (annotations / "instances_val2017.json").write_text(json.dumps({"info": {},
        "images": [{"id": 1, "file_name": "fixture.png", "width": 64, "height": 64}],
        "categories": [{"id": category, "name": f"fixture_{category}"} for category in range(1, 91)],
        "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 20],
                         "area": 400, "iscrowd": 0}]}), encoding="utf-8")
    data = dataset(tmp_path, "val", 64)
    torch.manual_seed(0)
    args = populate_args(**RFDETRMediumConfig(pretrain_weights="software-fixture-only.pth", device="cpu", resolution=64).model_dump())
    model = build_model(args).eval()
    backbone = model.backbone[0].encoder.encoder
    assert len(backbone.encoder.layer) == 12 and backbone.config.hidden_size == 384
    device = torch.device("cpu")
    scores, ids, losses = gradient_scores(model, backbone, args, data, 1, device, tmp_path)
    assert len(scores) == 12 and ids == [1] and losses[0] > 0
    criterion, postprocessors = build_criterion_and_postprocessors(args)
    candidate = copy.deepcopy(backbone).eval()
    prune_encoder(candidate, {0: {"qk": [list(range(56)) for _ in range(6)], "v": [list(range(60)) for _ in range(6)]}})
    timing = full_latency(model, backbone, candidate, data, [0], postprocessors, device, 0, 2)
    assert len(timing["candidate_ms"]) == 2 and timing["candidate_mean_ms"] > 0
    assert timing["label_input"] is False and model.backbone[0].encoder.encoder is backbone
    result = measure_ap(model, args, data, 1, device, tmp_path, "entry_smoke")
    assert result["image_ids"] == [1] and result["max_dets"] == 100
    assert result["full_coco_val2017"] is False and result["scale"] == "0-100"
    assert result["metrics"]["AP"] is not None
    predictions = [json.loads(line) for line in (tmp_path / "entry_smoke_predictions.jsonl").read_text().splitlines()]
    assert predictions and all(row["image_id"] == 1 and 1 <= row["category_id"] <= 90 for row in predictions)


def test_measure_ap_batched_matches_single_image_results(tmp_path: Path) -> None:
    coco = tmp_path / "coco"
    annotations = coco / "annotations"
    val_dir = coco / "val2017"
    annotations.mkdir(parents=True)
    val_dir.mkdir(parents=True)
    image_entries = []
    annotation_entries = []
    for image_id in (1, 2, 3):
        image_path = val_dir / f"fixture_{image_id}.png"
        Image.new("RGB", (64, 64), (image_id * 40, 128, 255 - image_id * 40)).save(image_path)
        image_entries.append({"id": image_id, "file_name": image_path.name, "width": 64, "height": 64})
        annotation_entries.append({
            "id": image_id, "image_id": image_id, "category_id": 1,
            "bbox": [10, 10, 20, 20], "area": 400, "iscrowd": 0,
        })
    (annotations / "instances_val2017.json").write_text(json.dumps({
        "info": {},
        "images": image_entries,
        "categories": [{"id": category, "name": f"fixture_{category}"} for category in range(1, 91)],
        "annotations": annotation_entries,
    }), encoding="utf-8")
    data = dataset(coco, "val", 64)
    torch.manual_seed(0)
    args = populate_args(**RFDETRMediumConfig(pretrain_weights="software-fixture-only.pth", device="cpu", resolution=64).model_dump())
    model = build_model(args).eval()
    device = torch.device("cpu")
    single = measure_ap(model, args, data, 3, device, tmp_path, "bs1", batch_size=1)
    batched = measure_ap(model, args, data, 3, device, tmp_path, "bs2", batch_size=2)
    assert single["image_ids"] == batched["image_ids"] == [1, 2, 3]
    assert single["metrics"]["AP"] == pytest.approx(batched["metrics"]["AP"], abs=1e-6)
    rows_b1 = [json.loads(line) for line in (tmp_path / "bs1_predictions.jsonl").read_text().splitlines()]
    rows_b2 = [json.loads(line) for line in (tmp_path / "bs2_predictions.jsonl").read_text().splitlines()]
    assert len(rows_b1) == len(rows_b2)
    for r1, r2 in zip(rows_b1, rows_b2):
        assert r1["image_id"] == r2["image_id"] and r1["category_id"] == r2["category_id"]
        assert r1["score"] == pytest.approx(r2["score"], abs=1e-5)
        assert r1["bbox"] == pytest.approx(r2["bbox"], abs=1e-4)
