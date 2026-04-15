from __future__ import annotations

import argparse
import json
from pathlib import Path

from transformers import AutoConfig, AutoTokenizer

from .calib_data import load_calibration_records
from .calib_encode import encode_records, load_encode_messages
from .calib_saliency import (
    ExpertSaliencyAccumulator,
    build_manifest_from_saliency,
    write_saliency_json,
    write_saliency_pt,
)
from .calib_streaming import batch_token_ids, run_streaming_calibration
from .report import write_manifest_json


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--data-jsonl", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--target-routed-experts", type=int, required=True)
    parser.add_argument("--experts-per-group-to-keep", type=int, required=True)
    parser.add_argument("--max-samples", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", default="bfloat16")
    return parser


def load_tokenizer(model_dir: Path):
    kwargs = {
        "trust_remote_code": True,
        "fix_mistral_regex": True,
    }
    try:
        return AutoTokenizer.from_pretrained(model_dir, **kwargs)
    except TypeError as exc:
        if "fix_mistral_regex" not in str(exc):
            raise
    return AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)


def validate_args(args: argparse.Namespace, config) -> None:
    model_dir = Path(args.model_dir)
    data_jsonl = Path(args.data_jsonl)
    if not model_dir.exists():
        raise FileNotFoundError(f"model directory does not exist: {model_dir}")
    if not (model_dir / "config.json").exists():
        raise FileNotFoundError(f"missing config.json in {model_dir}")
    if not (model_dir / "model.safetensors.index.json").exists():
        raise FileNotFoundError(f"missing model.safetensors.index.json in {model_dir}")
    if not data_jsonl.exists():
        raise FileNotFoundError(f"calibration data does not exist: {data_jsonl}")
    if args.max_samples <= 0:
        raise ValueError("max_samples must be > 0")
    if args.batch_size <= 0:
        raise ValueError("batch_size must be > 0")
    if args.max_seq_len <= 0:
        raise ValueError("max_seq_len must be > 0")
    expected = int(config.n_group) * args.experts_per_group_to_keep
    if args.target_routed_experts != expected:
        raise ValueError(
            "target_routed_experts must equal n_group * experts_per_group_to_keep"
        )


def write_calibration_report(
    path: Path,
    model_dir: Path,
    data_jsonl: Path,
    sample_count: int,
    batch_size: int,
    max_seq_len: int,
    device: str,
    dtype: str,
    target_routed_experts: int,
    manifest: dict,
    final_scores: dict[int, dict[int, float]],
) -> None:
    lines = [
        "# DeepSeek-V3 Forward-Only Calibration Report",
        "",
        f"- Model: `{model_dir}`",
        f"- Data: `{data_jsonl}`",
        f"- Samples: `{sample_count}`",
        f"- Batch size: `{batch_size}`",
        f"- Max seq len: `{max_seq_len}`",
        f"- Device: `{device}`",
        f"- Dtype: `{dtype}`",
        f"- Target routed experts: `{target_routed_experts}`",
        "",
        "## Layer Selections",
    ]
    for layer_idx, selection in sorted(manifest.items()):
        lines.append(f"- Layer {layer_idx}: {selection.kept_expert_ids}")
        top_scores = sorted(
            final_scores.get(layer_idx, {}).items(),
            key=lambda item: item[1],
            reverse=True,
        )[:5]
        if top_scores:
            summary = ", ".join(f"{expert_id} ({score:.6f})" for expert_id, score in top_scores)
            lines.append(f"  - Top saliency: {summary}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    model_dir = Path(args.model_dir)
    data_jsonl = Path(args.data_jsonl)
    output_dir = Path(args.output_dir)

    config = AutoConfig.from_pretrained(model_dir, trust_remote_code=True)
    validate_args(args, config)

    tokenizer = load_tokenizer(model_dir)
    encode_messages_fn = load_encode_messages(model_dir)
    records = load_calibration_records(data_jsonl, max_samples=args.max_samples)
    token_ids = encode_records(
        records,
        tokenizer=tokenizer,
        encode_messages_fn=encode_messages_fn,
        max_seq_len=args.max_seq_len,
    )

    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = tokenizer.eos_token_id
    if pad_token_id is None:
        raise ValueError("tokenizer must define pad_token_id or eos_token_id")

    batches = batch_token_ids(
        token_ids=token_ids,
        batch_size=args.batch_size,
        pad_token_id=pad_token_id,
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    accumulator = ExpertSaliencyAccumulator()
    run_streaming_calibration(
        model_dir=model_dir,
        batches=batches,
        device_name=args.device,
        dtype_name=args.dtype,
        accumulator=accumulator,
    )
    final_scores = accumulator.final_scores()
    if not final_scores:
        raise ValueError("calibration completed without collecting any MoE saliency")

    manifest = build_manifest_from_saliency(
        layer_scores=final_scores,
        num_groups=int(config.n_group),
        experts_per_group_to_keep=args.experts_per_group_to_keep,
        total_num_experts=int(config.n_routed_experts),
    )

    write_saliency_pt(output_dir / "expert_saliency.pt", accumulator)
    write_saliency_json(output_dir / "expert_saliency.json", accumulator)
    write_manifest_json(output_dir / "prune_manifest.json", manifest)
    write_calibration_report(
        output_dir / "calibration_report.md",
        model_dir=model_dir,
        data_jsonl=data_jsonl,
        sample_count=len(token_ids),
        batch_size=args.batch_size,
        max_seq_len=args.max_seq_len,
        device=args.device,
        dtype=args.dtype,
        target_routed_experts=args.target_routed_experts,
        manifest=manifest,
        final_scores=final_scores,
    )
    (output_dir / "calibration_config.json").write_text(
        json.dumps(
            {
                "model_dir": str(model_dir),
                "data_jsonl": str(data_jsonl),
                "sample_count": len(token_ids),
                "batch_size": args.batch_size,
                "max_seq_len": args.max_seq_len,
                "device": args.device,
                "dtype": args.dtype,
                "target_routed_experts": args.target_routed_experts,
                "experts_per_group_to_keep": args.experts_per_group_to_keep,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    return 0
