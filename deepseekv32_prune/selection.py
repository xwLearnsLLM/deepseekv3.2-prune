from __future__ import annotations

import torch

from .manifest import LayerSelection, build_layer_selection


def build_group_ranges(num_experts: int, num_groups: int) -> list[range]:
    if num_experts % num_groups != 0:
        raise ValueError("num_experts must be divisible by num_groups")
    width = num_experts // num_groups
    return [range(group * width, (group + 1) * width) for group in range(num_groups)]


def select_top_experts_by_group_norm(
    gate_weight: torch.Tensor,
    num_groups: int,
    experts_per_group_to_keep: int,
) -> list[int]:
    norms = gate_weight.to(torch.float32).norm(dim=1)
    kept: list[int] = []
    for group_range in build_group_ranges(gate_weight.shape[0], num_groups):
        group_ids = list(group_range)
        ranked = sorted(group_ids, key=lambda idx: float(norms[idx]), reverse=True)
        kept.extend(ranked[:experts_per_group_to_keep])
    return kept


def selection_from_gate(
    layer_idx: int,
    gate_weight: torch.Tensor,
    num_groups: int,
    experts_per_group_to_keep: int,
) -> LayerSelection:
    kept_expert_ids = select_top_experts_by_group_norm(
        gate_weight=gate_weight,
        num_groups=num_groups,
        experts_per_group_to_keep=experts_per_group_to_keep,
    )
    return build_layer_selection(layer_idx=layer_idx, kept_expert_ids=kept_expert_ids)
