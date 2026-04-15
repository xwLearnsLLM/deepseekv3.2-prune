from __future__ import annotations

import torch

from deepseekv32_prune.selection_reap_lite import (
    combine_scores,
    compute_expert_weight_scores,
    compute_router_scores,
    selection_from_reap_lite_scores,
)


def test_compute_router_scores_l2_returns_row_norms() -> None:
    gate = torch.tensor([[3.0, 4.0], [5.0, 12.0]], dtype=torch.float32)

    scores = compute_router_scores(gate, metric="l2")

    assert torch.allclose(scores, torch.tensor([5.0, 13.0], dtype=torch.float32))


def test_compute_expert_weight_scores_mean_l2_averages_proj_norms() -> None:
    expert_tensors = {
        0: {
            "gate_proj.weight": torch.tensor([[3.0, 4.0]], dtype=torch.float32),
            "up_proj.weight": torch.tensor([[6.0, 8.0]], dtype=torch.float32),
            "down_proj.weight": torch.tensor([[5.0, 12.0]], dtype=torch.float32),
        }
    }

    scores = compute_expert_weight_scores(expert_tensors, metric="mean_l2")

    expected = torch.tensor([(5.0 + 10.0 + 13.0) / 3.0], dtype=torch.float32)
    assert torch.allclose(scores, expected)


def test_combine_scores_mul_normalizes_each_side_before_product() -> None:
    combined = combine_scores(
        router_scores=torch.tensor([2.0, 4.0], dtype=torch.float32),
        expert_scores=torch.tensor([3.0, 6.0], dtype=torch.float32),
        combine="mul",
        eps=1e-12,
    )

    assert torch.allclose(combined, torch.tensor([0.25, 1.0], dtype=torch.float32))


def test_selection_from_reap_lite_scores_keeps_top_per_group() -> None:
    selection = selection_from_reap_lite_scores(
        layer_idx=1,
        combined_scores=torch.tensor([0.9, 0.2, 0.8, 0.1], dtype=torch.float32),
        num_groups=2,
        experts_per_group_to_keep=1,
    )

    assert selection.kept_expert_ids == [0, 2]
    assert selection.new_to_old == {0: 0, 1: 2}
