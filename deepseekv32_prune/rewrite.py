from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any

from safetensors import safe_open
from safetensors.torch import save_file

from .manifest import LayerSelection


EXPERT_RE = re.compile(r"^model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(.+)$")
GATE_RE = re.compile(r"^model\.layers\.(\d+)\.mlp\.gate\.weight$")
BIAS_RE = re.compile(r"^model\.layers\.(\d+)\.mlp\.gate\.e_score_correction_bias$")
SUPPORT_FILE_NAMES = [
    "tokenizer.json",
    "tokenizer_config.json",
    "generation_config.json",
    "configuration.json",
]


def rewrite_model_directory(
    source_dir: Path,
    output_dir: Path,
    manifest: dict[int, LayerSelection],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    index = json.loads((source_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map = index["weight_map"]
    shard_names = sorted(set(weight_map.values()))
    new_weight_map: dict[str, str] = {}

    for shard_name in shard_names:
        shard_tensors: dict[str, Any] = {}
        with safe_open(str(source_dir / shard_name), framework="pt") as shard:
            for name in shard.keys():
                rewritten = rewrite_tensor(
                    name=name,
                    tensor=shard.get_tensor(name),
                    manifest=manifest,
                )
                if rewritten is None:
                    continue
                new_name, new_tensor = rewritten
                shard_tensors[new_name] = new_tensor
                new_weight_map[new_name] = shard_name
        if shard_tensors:
            save_file(shard_tensors, str(output_dir / shard_name))

    copy_support_files(source_dir=source_dir, output_dir=output_dir)
    validate_output_layout(output_dir=output_dir, weight_map=new_weight_map)
    (output_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {"metadata": index.get("metadata", {}), "weight_map": new_weight_map},
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )


def copy_support_files(source_dir: Path, output_dir: Path) -> None:
    for extra_name in SUPPORT_FILE_NAMES:
        source_path = source_dir / extra_name
        if source_path.exists():
            shutil.copy2(source_path, output_dir / extra_name)
    source_encoding = source_dir / "encoding"
    if source_encoding.exists():
        shutil.copytree(source_encoding, output_dir / "encoding", dirs_exist_ok=True)


def validate_output_layout(output_dir: Path, weight_map: dict[str, str]) -> None:
    if not output_dir.exists():
        raise ValueError("output directory was not created")
    for weight_name, shard_name in weight_map.items():
        if not (output_dir / shard_name).exists():
            raise ValueError(f"missing shard for {weight_name}: {shard_name}")


def rewrite_tensor(
    name: str,
    tensor: Any,
    manifest: dict[int, LayerSelection],
) -> tuple[str, Any] | None:
    expert_match = EXPERT_RE.match(name)
    if expert_match:
        layer_idx = int(expert_match.group(1))
        old_expert_id = int(expert_match.group(2))
        suffix = expert_match.group(3)
        selection = manifest.get(layer_idx)
        if selection is None or old_expert_id not in selection.old_to_new:
            return None
        new_expert_id = selection.old_to_new[old_expert_id]
        new_name = f"model.layers.{layer_idx}.mlp.experts.{new_expert_id}.{suffix}"
        return new_name, tensor

    gate_match = GATE_RE.match(name)
    if gate_match:
        layer_idx = int(gate_match.group(1))
        selection = manifest.get(layer_idx)
        if selection is None:
            return name, tensor
        return name, tensor[selection.kept_expert_ids]

    bias_match = BIAS_RE.match(name)
    if bias_match:
        layer_idx = int(bias_match.group(1))
        selection = manifest.get(layer_idx)
        if selection is None:
            return name, tensor
        return name, tensor[selection.kept_expert_ids]

    return name, tensor
