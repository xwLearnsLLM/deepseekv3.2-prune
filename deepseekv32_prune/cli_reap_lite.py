from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from safetensors import safe_open

from .config_ops import rewrite_config_for_pruning, validate_layer_selections
from .report import write_manifest_json, write_report_markdown
from .rewrite import rewrite_model_directory
from .selection_reap_lite import (
    EXPERT_WEIGHT_SUFFIXES,
    describe_group_scores,
    score_experts,
    selection_from_reap_lite_scores,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-model-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--target-routed-experts", type=int, default=16)
    parser.add_argument("--experts-per-group-to-keep", type=int, default=2)
    parser.add_argument("--router-score-metric", default="l2")
    parser.add_argument("--expert-score-metric", default="mean_l2")
    parser.add_argument("--score-combine", default="mul")
    parser.add_argument("--score-eps", type=float, default=1e-12)
    parser.add_argument("--calibration-data")
    parser.add_argument("--calibration-format")
    parser.add_argument("--activation-score-source")
    return parser


def ensure_supported_args(args: argparse.Namespace, num_groups: int) -> None:
    if args.calibration_data or args.calibration_format or args.activation_score_source:
        raise ValueError(
            "activation-aware calibration is reserved for future reap_calib support"
        )
    if args.target_routed_experts != num_groups * args.experts_per_group_to_keep:
        raise ValueError(
            "target_routed_experts must equal n_group * experts_per_group_to_keep"
        )


def load_named_tensors(
    source_dir: Path,
    weight_index: dict[str, str],
    tensor_names: list[str],
) -> dict[str, object]:
    shard_to_names: dict[str, list[str]] = defaultdict(list)
    for tensor_name in tensor_names:
        if tensor_name not in weight_index:
            raise ValueError(f"missing tensor in weight index: {tensor_name}")
        shard_to_names[weight_index[tensor_name]].append(tensor_name)

    tensors: dict[str, object] = {}
    for shard_name, names in shard_to_names.items():
        with safe_open(str(source_dir / shard_name), framework="pt") as shard:
            for tensor_name in names:
                try:
                    tensors[tensor_name] = shard.get_tensor(tensor_name)
                except Exception as exc:  # pragma: no cover - defensive path
                    raise ValueError(f"failed to load tensor: {tensor_name}") from exc
    return tensors


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    source_dir = Path(args.input_model_dir)
    output_dir = Path(args.output_dir)
    config_path = source_dir / "config.json"
    index_path = source_dir / "model.safetensors.index.json"

    if not source_dir.exists():
        raise FileNotFoundError(f"input model directory does not exist: {source_dir}")
    if not config_path.exists():
        raise FileNotFoundError(f"missing config.json: {config_path}")
    if not index_path.exists():
        raise FileNotFoundError(f"missing model.safetensors.index.json: {index_path}")

    config = json.loads(config_path.read_text(encoding="utf-8"))
    weight_index = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]

    first_moe_layer = int(config["first_k_dense_replace"])
    num_groups = int(config["n_group"])
    num_hidden_layers = int(config.get("num_hidden_layers", first_moe_layer))
    source_num_experts = int(config["n_routed_experts"])

    ensure_supported_args(args, num_groups=num_groups)

    manifest = {}
    layer_group_details: dict[int, list[str]] = {}

    for layer_idx in range(first_moe_layer, num_hidden_layers):
        gate_name = f"model.layers.{layer_idx}.mlp.gate.weight"
        if gate_name not in weight_index:
            continue

        tensor_names = [gate_name]
        for expert_id in range(source_num_experts):
            for suffix in EXPERT_WEIGHT_SUFFIXES:
                tensor_names.append(
                    f"model.layers.{layer_idx}.mlp.experts.{expert_id}.{suffix}"
                )
        tensors = load_named_tensors(source_dir, weight_index, tensor_names)

        gate_weight = tensors[gate_name]
        expert_tensors = {
            expert_id: {
                suffix: tensors[f"model.layers.{layer_idx}.mlp.experts.{expert_id}.{suffix}"]
                for suffix in EXPERT_WEIGHT_SUFFIXES
            }
            for expert_id in range(source_num_experts)
        }

        combined_scores = score_experts(
            gate_weight=gate_weight,
            expert_tensors=expert_tensors,
            router_score_metric=args.router_score_metric,
            expert_score_metric=args.expert_score_metric,
            score_combine=args.score_combine,
            score_eps=args.score_eps,
        )
        selection = selection_from_reap_lite_scores(
            layer_idx=layer_idx,
            combined_scores=combined_scores,
            num_groups=num_groups,
            experts_per_group_to_keep=args.experts_per_group_to_keep,
        )
        manifest[layer_idx] = selection
        layer_group_details[layer_idx] = describe_group_scores(
            combined_scores=combined_scores,
            num_groups=num_groups,
            kept_expert_ids=selection.kept_expert_ids,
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
        source_dir=source_dir,
        output_dir=output_dir,
        manifest=manifest,
        target_routed_experts=args.target_routed_experts,
        metadata={
            "selection_method": "reap_lite",
            "router_score_metric": args.router_score_metric,
            "expert_score_metric": args.expert_score_metric,
            "score_combine": args.score_combine,
        },
        layer_details=layer_group_details,
    )
    return 0
