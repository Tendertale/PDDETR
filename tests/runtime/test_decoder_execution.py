from __future__ import annotations

import pytest
import torch
from torch import nn

from rfdetr.models.decoder_execution import DecoderExecution
from rfdetr.models.lwdetr import LWDETR
from rfdetr.util.misc import NestedTensor


class _Backbone(nn.Module):
    def forward(self, samples: NestedTensor):
        batch_size = samples.tensors.shape[0]
        device = samples.tensors.device
        feature = NestedTensor(
            torch.zeros((batch_size, 4, 2, 2), device=device),
            torch.zeros((batch_size, 2, 2), dtype=torch.bool, device=device),
        )
        return [feature], [torch.zeros((batch_size, 4, 2, 2), device=device)]


class _Transformer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.d_model = 4
        self.dec_layers = 4
        self.decoder = nn.Module()
        self.calls: list[tuple[int | None, int]] = []

    def forward(self, srcs, masks, poss, refpoints, queries, run_layers=None):
        self.calls.append((run_layers, int(refpoints.shape[0])))
        batch_size = srcs[0].shape[0]
        depth = int(run_layers or self.dec_layers)
        query_count = int(refpoints.shape[0])
        device = srcs[0].device
        return (
            torch.zeros((depth, batch_size, query_count, self.d_model), device=device),
            torch.zeros((depth, batch_size, query_count, 4), device=device),
            None,
            None,
        )


def _model() -> tuple[LWDETR, _Transformer]:
    transformer = _Transformer()
    model = LWDETR(
        backbone=_Backbone(),
        transformer=transformer,
        segmentation_head=None,
        num_classes=3,
        num_queries=300,
    )
    return model.eval(), transformer


def _sample(batch_size: int = 1) -> NestedTensor:
    return NestedTensor(
        torch.zeros((batch_size, 3, 8, 8)),
        torch.zeros((batch_size, 8, 8), dtype=torch.bool),
    )


def test_decoder_execution_validates_model_limits() -> None:
    execution = DecoderExecution(depth=2, query=128)
    execution.validate(max_depth=4, max_query=300, batch_size=1)
    execution.validate(max_depth=4, max_query=300, batch_size=2)

    with pytest.raises(ValueError, match="batch_size"):
        execution.validate(max_depth=4, max_query=300, batch_size=0)
    with pytest.raises(ValueError, match="depth"):
        DecoderExecution(depth=5, query=128).validate(4, 300, 1)
    with pytest.raises(ValueError, match="query"):
        DecoderExecution(depth=2, query=301).validate(4, 300, 1)


def test_lwdetr_executes_one_explicit_pair_in_one_transformer_call() -> None:
    model, transformer = _model()

    output = model(_sample(), decoder_execution=DecoderExecution(depth=2, query=128))

    assert transformer.calls == [(2, 128)]
    assert output["pred_logits"].shape[1] == 128
    assert output["executed_depth"].item() == 2
    assert output["executed_query"].item() == 128


def test_lwdetr_supports_batched_explicit_pair_while_dynamic_routing_stays_batch_one() -> None:
    model, transformer = _model()

    batched = model(_sample(batch_size=2), decoder_execution=DecoderExecution(depth=2, query=128))

    assert transformer.calls == [(2, 128)]
    assert batched["pred_logits"].shape == (2, 128, 3)

    class _Controller:
        def get_action(self, *args, **kwargs):
            raise AssertionError("batch_size=2 dynamic routing must be rejected before controller")

    model.set_pair_controller(_Controller())
    with pytest.raises(ValueError, match="batch_size=1"):
        model(_sample(batch_size=2))
