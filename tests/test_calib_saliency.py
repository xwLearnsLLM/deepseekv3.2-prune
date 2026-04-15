from __future__ import annotations

import torch

from deepseekv32_prune.calib_saliency import (
    ExpertSaliencyAccumulator,
    build_manifest_from_saliency,
)


def test_expert_saliency_accumulator_tracks_reap_statistics() -> None:
    acc = ExpertSaliencyAccumulator()
    acc.update(
        layer_idx=3,
        expert_ids=torch.tensor([1, 1, 2]),
        router_weights=torch.tensor([0.5, 0.25, 0.75]),
        activation_norms=torch.tensor([2.0, 4.0, 6.0]),
    )

    layer_stats = acc.layer_stats(3)
    assert layer_stats[1]["selected_token_count"] == 2
    assert layer_stats[1]["router_weight_sum"] == 0.75
    assert layer_stats[1]["activation_norm_sum"] == 6.0
    assert layer_stats[1]["reap_score_sum"] == 2.0


def test_build_manifest_from_saliency_selects_top_scores_per_group() -> None:
    manifest = build_manifest_from_saliency(
        layer_scores={
            3: {0: 0.1, 1: 0.8, 2: 0.2, 3: 0.7},
        },
        num_groups=2,
        experts_per_group_to_keep=1,
    )

    assert manifest[3].kept_expert_ids == [1, 3]
