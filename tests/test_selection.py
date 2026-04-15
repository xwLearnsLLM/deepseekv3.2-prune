from __future__ import annotations

import pytest
import torch

from deepseekv32_prune.manifest import build_layer_selection
from deepseekv32_prune.selection import (
    build_group_ranges,
    select_top_experts_by_group_norm,
    selection_from_gate,
)


def test_build_group_ranges_even_split() -> None:
    assert build_group_ranges(num_experts=16, num_groups=4) == [
        range(0, 4),
        range(4, 8),
        range(8, 12),
        range(12, 16),
    ]


def test_select_top_experts_by_group_norm_picks_two_per_group() -> None:
    gate = torch.tensor(
        [
            [9.0, 0.0],
            [8.0, 0.0],
            [1.0, 0.0],
            [0.5, 0.0],
            [7.0, 0.0],
            [6.0, 0.0],
            [0.4, 0.0],
            [0.1, 0.0],
        ],
        dtype=torch.float32,
    )

    kept = select_top_experts_by_group_norm(
        gate_weight=gate,
        num_groups=2,
        experts_per_group_to_keep=2,
    )

    assert kept == [0, 1, 4, 5]


def test_selection_from_gate_builds_old_to_new_mapping() -> None:
    gate = torch.tensor(
        [[10.0], [9.0], [2.0], [1.0], [8.0], [7.0], [0.5], [0.2]],
        dtype=torch.float32,
    )

    selection = selection_from_gate(
        layer_idx=3,
        gate_weight=gate,
        num_groups=2,
        experts_per_group_to_keep=2,
    )

    assert selection.layer_idx == 3
    assert selection.kept_expert_ids == [0, 1, 4, 5]
    assert selection.new_to_old == {0: 0, 1: 1, 2: 4, 3: 5}
    assert selection.old_to_new == {0: 0, 1: 1, 4: 2, 5: 3}


def test_build_layer_selection_rejects_duplicate_ids() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        build_layer_selection(layer_idx=7, kept_expert_ids=[1, 1, 3, 4])
