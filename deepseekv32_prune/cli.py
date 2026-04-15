from __future__ import annotations

import argparse
import json
from pathlib import Path

from safetensors import safe_open

from .config_ops import rewrite_config_for_pruning, validate_layer_selections
from .report import write_manifest_json, write_report_markdown
from .rewrite import rewrite_model_directory
from .selection import selection_from_gate


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-model-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--target-routed-experts", type=int, default=16)
    parser.add_argument("--experts-per-group-to-keep", type=int, default=2)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    source_dir = Path(args.input_model_dir)
    output_dir = Path(args.output_dir)

    config = json.loads((source_dir / "config.json").read_text(encoding="utf-8"))
    weight_index = json.loads(
        (source_dir / "model.safetensors.index.json").read_text(encoding="utf-8")
    )["weight_map"]

    manifest = {}
    first_moe_layer = int(config["first_k_dense_replace"])
    num_groups = int(config["n_group"])

    for layer_idx in range(first_moe_layer, int(config.get("num_hidden_layers", first_moe_layer))):
        gate_name = f"model.layers.{layer_idx}.mlp.gate.weight"
        if gate_name not in weight_index:
            continue
        shard_name = weight_index[gate_name]
        with safe_open(str(source_dir / shard_name), framework="pt") as shard:
            gate_weight = shard.get_tensor(gate_name)
        manifest[layer_idx] = selection_from_gate(
            layer_idx=layer_idx,
            gate_weight=gate_weight,
            num_groups=num_groups,
            experts_per_group_to_keep=args.experts_per_group_to_keep,
        )

    validate_layer_selections(manifest, target_routed_experts=args.target_routed_experts)
    rewrite_model_directory(source_dir=source_dir, output_dir=output_dir, manifest=manifest)
    pruned_config = rewrite_config_for_pruning(config, args.target_routed_experts)
    (output_dir / "config.json").write_text(
        json.dumps(pruned_config, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    write_manifest_json(output_dir / "prune_manifest.json", manifest)
    write_report_markdown(
        output_dir / "prune_report.md",
        source_dir,
        output_dir,
        manifest,
        args.target_routed_experts,
    )
    return 0
