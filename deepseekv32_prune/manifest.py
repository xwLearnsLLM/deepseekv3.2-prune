from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LayerSelection:
    layer_idx: int
    kept_expert_ids: list[int]
    new_to_old: dict[int, int]
    old_to_new: dict[int, int]


@dataclass(frozen=True)
class SelectionManifest:
    layers: dict[int, LayerSelection]


def build_layer_selection(layer_idx: int, kept_expert_ids: list[int]) -> LayerSelection:
    if len(set(kept_expert_ids)) != len(kept_expert_ids):
        raise ValueError("duplicate expert ids are not allowed")
    new_to_old = {new_id: old_id for new_id, old_id in enumerate(kept_expert_ids)}
    old_to_new = {old_id: new_id for new_id, old_id in new_to_old.items()}
    return LayerSelection(
        layer_idx=layer_idx,
        kept_expert_ids=kept_expert_ids,
        new_to_old=new_to_old,
        old_to_new=old_to_new,
    )
