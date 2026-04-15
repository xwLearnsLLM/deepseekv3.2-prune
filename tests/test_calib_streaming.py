from __future__ import annotations

from types import SimpleNamespace

import torch

from deepseekv32_prune.calib_saliency import ExpertSaliencyAccumulator
from deepseekv32_prune.calib_streaming import (
    build_batch_tensors,
    make_observed_moe,
    normalize_attention_implementation,
    prepare_module_for_inference,
)


def test_build_batch_tensors_right_pads_sequences() -> None:
    input_ids, attention_mask, position_ids = build_batch_tensors(
        [[1, 2, 3], [4, 5]],
        pad_token_id=0,
    )

    assert input_ids.tolist() == [[1, 2, 3], [4, 5, 0]]
    assert attention_mask.tolist() == [[1, 1, 1], [1, 1, 0]]
    assert position_ids.tolist() == [[0, 1, 2], [0, 1, 2]]


def test_make_observed_moe_updates_accumulator() -> None:
    class ToyExpert(torch.nn.Module):
        def forward(self, x):
            return x * 2

    class ToyGate(torch.nn.Module):
        def forward(self, hidden_states):
            return torch.tensor([[0, 1]]), torch.tensor([[0.25, 0.75]])

    class ToyShared(torch.nn.Module):
        def forward(self, x):
            return torch.zeros_like(x)

    class ToyMoE(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.experts = torch.nn.ModuleList([ToyExpert(), ToyExpert()])
            self.gate = ToyGate()
            self.shared_experts = ToyShared()

    acc = ExpertSaliencyAccumulator()
    moe = make_observed_moe(ToyMoE(), layer_idx=3, accumulator=acc)
    hidden = torch.tensor([[[3.0, 4.0]]])
    _ = moe(hidden)

    scores = acc.final_scores()
    assert 3 in scores
    assert 0 in scores[3]
    assert 1 in scores[3]


def test_prepare_module_for_inference_casts_floating_weights() -> None:
    module = torch.nn.Linear(4, 2, bias=False, dtype=torch.float32)

    module = prepare_module_for_inference(
        module,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
    )

    assert module.weight.dtype == torch.bfloat16


def test_normalize_attention_implementation_defaults_to_eager() -> None:
    config = SimpleNamespace(_attn_implementation=None)

    config = normalize_attention_implementation(config)

    assert config._attn_implementation == "eager"
