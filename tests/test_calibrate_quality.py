from __future__ import annotations

import torch

from RLUpdate.src.calibrate import FixedActionController
from rfdetr.models.lwdetr import PostProcess


def test_fixed_action_controller_returns_exact_depth_and_query() -> None:
    controller = FixedActionController(num_layers=3, num_queries=17)

    action, _, _, _ = controller.get_action(torch.zeros(2, 4))

    assert action["num_layers"].tolist() == [3, 3]
    assert action["num_queries"].tolist() == [17, 17]


def test_postprocess_limits_topk_to_available_low_query_candidates() -> None:
    postprocess = PostProcess(num_select=300)
    outputs = {
        "pred_logits": torch.randn(1, 1, 91),
        "pred_boxes": torch.tensor([[[0.5, 0.5, 0.2, 0.2]]], dtype=torch.float32),
    }

    results = postprocess(outputs, torch.tensor([[100, 200]], dtype=torch.int64))

    assert len(results) == 1
    assert results[0]["scores"].shape == (91,)
    assert results[0]["labels"].shape == (91,)
    assert results[0]["boxes"].shape == (91, 4)


def test_postprocess_keeps_original_num_select_when_candidates_are_sufficient() -> None:
    postprocess = PostProcess(num_select=300)
    outputs = {
        "pred_logits": torch.randn(1, 4, 91),
        "pred_boxes": torch.rand(1, 4, 4),
    }

    results = postprocess(outputs, torch.tensor([[100, 200]], dtype=torch.int64))

    assert results[0]["scores"].shape == (300,)
    assert results[0]["labels"].shape == (300,)
    assert results[0]["boxes"].shape == (300, 4)
