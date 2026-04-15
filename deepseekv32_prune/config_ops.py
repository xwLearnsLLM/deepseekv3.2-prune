from __future__ import annotations

from copy import deepcopy

from .manifest import LayerSelection


def rewrite_config_for_pruning(source_config: dict, target_routed_experts: int) -> dict:
    updated = deepcopy(source_config)
    updated["n_routed_experts"] = target_routed_experts
    validate_routing_config(updated)
    return updated


def validate_routing_config(config: dict) -> None:
    n_routed_experts = int(config["n_routed_experts"])
    n_group = int(config["n_group"])
    topk_group = int(config["topk_group"])
    num_experts_per_tok = int(config["num_experts_per_tok"])

    if n_routed_experts % n_group != 0:
        raise ValueError("n_routed_experts must be divisible by n_group")
    if topk_group > n_group:
        raise ValueError("topk_group must be <= n_group")
    if num_experts_per_tok > n_routed_experts:
        raise ValueError("num_experts_per_tok must be <= n_routed_experts")

    experts_per_group = n_routed_experts // n_group
    if num_experts_per_tok > topk_group * experts_per_group:
        raise ValueError(
            "num_experts_per_tok exceeds the grouped-topk capacity after pruning"
        )


def validate_layer_selections(
    manifest: dict[int, LayerSelection],
    target_routed_experts: int,
) -> None:
    counts = {len(selection.kept_expert_ids) for selection in manifest.values()}
    if counts != {target_routed_experts}:
        raise ValueError("all MoE layers must keep the same number of experts")
    for layer_idx, selection in manifest.items():
        if len(selection.old_to_new) != len(selection.kept_expert_ids):
            raise ValueError(f"layer {layer_idx} has duplicate expert ids")
