from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import torch

from .manifest import LayerSelection, build_layer_selection
from .selection import build_group_ranges


class ExpertSaliencyAccumulator:
    def __init__(self) -> None:
        self._stats = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))

    def update(
        self,
        layer_idx: int,
        expert_ids: torch.Tensor,
        router_weights: torch.Tensor,
        activation_norms: torch.Tensor,
    ) -> None:
        expert_ids = expert_ids.to("cpu")
        router_weights = router_weights.to(torch.float32).cpu()
        activation_norms = activation_norms.to(torch.float32).cpu()
        reap_scores = router_weights * activation_norms

        for expert_id, router_weight, activation_norm, reap_score in zip(
            expert_ids.tolist(),
            router_weights.tolist(),
            activation_norms.tolist(),
            reap_scores.tolist(),
        ):
            stats = self._stats[layer_idx][expert_id]
            stats["router_weight_sum"] += float(router_weight)
            stats["activation_norm_sum"] += float(activation_norm)
            stats["reap_score_sum"] += float(reap_score)
            stats["selected_token_count"] += 1.0

    def layer_stats(self, layer_idx: int) -> dict[int, dict[str, float]]:
        return {
            expert_id: dict(stats)
            for expert_id, stats in self._stats[layer_idx].items()
        }

    def raw_stats(self) -> dict[int, dict[int, dict[str, float]]]:
        return {
            layer_idx: {
                expert_id: dict(stats)
                for expert_id, stats in experts.items()
            }
            for layer_idx, experts in self._stats.items()
        }

    def final_scores(self) -> dict[int, dict[int, float]]:
        scores: dict[int, dict[int, float]] = {}
        for layer_idx, experts in self._stats.items():
            scores[layer_idx] = {}
            for expert_id, stats in experts.items():
                selected_token_count = max(stats["selected_token_count"], 1.0)
                scores[layer_idx][expert_id] = (
                    stats["reap_score_sum"] / selected_token_count
                )
        return scores


def build_manifest_from_saliency(
    layer_scores: dict[int, dict[int, float]],
    num_groups: int,
    experts_per_group_to_keep: int,
    total_num_experts: int | None = None,
) -> dict[int, LayerSelection]:
    manifest: dict[int, LayerSelection] = {}
    for layer_idx, score_map in layer_scores.items():
        if not score_map:
            raise ValueError(f"layer {layer_idx} has no expert saliency scores")
        num_experts = total_num_experts or (max(score_map) + 1)
        kept_expert_ids: list[int] = []
        for group_range in build_group_ranges(num_experts, num_groups):
            ranked = sorted(
                list(group_range),
                key=lambda idx: score_map.get(idx, 0.0),
                reverse=True,
            )
            kept_expert_ids.extend(ranked[:experts_per_group_to_keep])
        manifest[layer_idx] = build_layer_selection(
            layer_idx=layer_idx,
            kept_expert_ids=kept_expert_ids,
        )
    return manifest


def write_saliency_pt(path: Path, accumulator: ExpertSaliencyAccumulator) -> None:
    payload = {}
    for layer_idx, experts in accumulator.raw_stats().items():
        payload[layer_idx] = {
            expert_id: {
                key: torch.tensor(value, dtype=torch.float32)
                for key, value in stats.items()
            }
            for expert_id, stats in experts.items()
        }
    torch.save(payload, path)


def write_saliency_json(path: Path, accumulator: ExpertSaliencyAccumulator) -> None:
    payload = {
        str(layer_idx): {
            str(expert_id): {
                **stats,
                "saliency": accumulator.final_scores()[layer_idx][expert_id],
            }
            for expert_id, stats in sorted(experts.items())
        }
        for layer_idx, experts in sorted(accumulator.raw_stats().items())
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
