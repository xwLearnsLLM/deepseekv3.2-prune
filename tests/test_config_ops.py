from __future__ import annotations

import pytest

from deepseekv32_prune.config_ops import (
    rewrite_config_for_pruning,
    validate_layer_selections,
    validate_routing_config,
)
from deepseekv32_prune.manifest import build_layer_selection


def test_rewrite_config_only_changes_routed_expert_count() -> None:
    source = {
        "n_routed_experts": 256,
        "n_group": 8,
        "topk_group": 4,
        "num_experts_per_tok": 8,
        "first_k_dense_replace": 3,
    }

    updated = rewrite_config_for_pruning(source, target_routed_experts=16)

    assert updated["n_routed_experts"] == 16
    assert updated["n_group"] == 8
    assert updated["topk_group"] == 4
    assert updated["num_experts_per_tok"] == 8
    assert source["n_routed_experts"] == 256


def test_validate_routing_config_accepts_pruned_grouped_topk_shape() -> None:
    validate_routing_config(
        {
            "n_routed_experts": 16,
            "n_group": 8,
            "topk_group": 4,
            "num_experts_per_tok": 8,
        }
    )


def test_validate_routing_config_rejects_too_many_selected_experts() -> None:
    with pytest.raises(ValueError, match="grouped-topk capacity"):
        validate_routing_config(
            {
                "n_routed_experts": 16,
                "n_group": 8,
                "topk_group": 2,
                "num_experts_per_tok": 8,
            }
        )


def test_validate_layer_selections_requires_uniform_count() -> None:
    manifest = {
        3: build_layer_selection(layer_idx=3, kept_expert_ids=[0, 1, 2, 3]),
        4: build_layer_selection(layer_idx=4, kept_expert_ids=[0, 1]),
    }

    with pytest.raises(ValueError, match="same number of experts"):
        validate_layer_selections(manifest, target_routed_experts=4)
