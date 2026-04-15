from __future__ import annotations

import torch

from .manifest import LayerSelection, build_layer_selection
from .selection import build_group_ranges


EXPERT_WEIGHT_SUFFIXES = (
    "gate_proj.weight",
    "up_proj.weight",
    "down_proj.weight",
)


def compute_router_scores(
    gate_weight: torch.Tensor,
    metric: str = "l2",
) -> torch.Tensor:
    if metric != "l2":
        raise ValueError(f"unsupported router score metric: {metric}")
    return gate_weight.to(torch.float32).norm(dim=1)


def compute_expert_weight_scores(
    expert_tensors: dict[int, dict[str, torch.Tensor]],
    metric: str = "mean_l2",
) -> torch.Tensor:
    if metric != "mean_l2":
        raise ValueError(f"unsupported expert score metric: {metric}")

    scores: list[torch.Tensor] = []
    for expert_id in sorted(expert_tensors):
        tensors = expert_tensors[expert_id]
        norms = []
        for suffix in EXPERT_WEIGHT_SUFFIXES:
            if suffix not in tensors:
                raise ValueError(f"missing expert tensor for {expert_id}: {suffix}")
            norms.append(tensors[suffix].to(torch.float32).norm())
        scores.append(torch.stack(norms).mean())
    return torch.stack(scores)


def combine_scores(
    router_scores: torch.Tensor,
    expert_scores: torch.Tensor,
    combine: str = "mul",
    eps: float = 1e-12,
) -> torch.Tensor:
    if combine != "mul":
        raise ValueError(f"unsupported score combine mode: {combine}")
    router_norm = router_scores / torch.clamp(router_scores.max(), min=eps)
    expert_norm = expert_scores / torch.clamp(expert_scores.max(), min=eps)
    return router_norm * expert_norm


def score_experts(
    gate_weight: torch.Tensor,
    expert_tensors: dict[int, dict[str, torch.Tensor]],
    router_score_metric: str = "l2",
    expert_score_metric: str = "mean_l2",
    score_combine: str = "mul",
    score_eps: float = 1e-12,
) -> torch.Tensor:
    router_scores = compute_router_scores(gate_weight, metric=router_score_metric)
    expert_scores = compute_expert_weight_scores(expert_tensors, metric=expert_score_metric)
    return combine_scores(
        router_scores=router_scores,
        expert_scores=expert_scores,
        combine=score_combine,
        eps=score_eps,
    )


def select_top_experts_by_group_score(
    scores: torch.Tensor,
    num_groups: int,
    experts_per_group_to_keep: int,
) -> list[int]:
    kept: list[int] = []
    for group_range in build_group_ranges(scores.shape[0], num_groups):
        group_ids = list(group_range)
        ranked = sorted(group_ids, key=lambda idx: float(scores[idx]), reverse=True)
        kept.extend(ranked[:experts_per_group_to_keep])
    return kept


def selection_from_reap_lite_scores(
    layer_idx: int,
    combined_scores: torch.Tensor,
    num_groups: int,
    experts_per_group_to_keep: int,
) -> LayerSelection:
    kept_expert_ids = select_top_experts_by_group_score(
        scores=combined_scores,
        num_groups=num_groups,
        experts_per_group_to_keep=experts_per_group_to_keep,
    )
    return build_layer_selection(layer_idx=layer_idx, kept_expert_ids=kept_expert_ids)


def describe_group_scores(
    combined_scores: torch.Tensor,
    num_groups: int,
    kept_expert_ids: list[int],
) -> list[str]:
    kept = set(kept_expert_ids)
    details: list[str] = []
    for group_idx, group_range in enumerate(build_group_ranges(combined_scores.shape[0], num_groups)):
        selected = [idx for idx in group_range if idx in kept]
        detail = ", ".join(
            f"{expert_id} ({float(combined_scores[expert_id]):.6f})" for expert_id in selected
        )
        details.append(f"Group {group_idx}: {detail}")
    return details
