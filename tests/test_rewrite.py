from __future__ import annotations

import json

from safetensors import safe_open

from conftest import build_toy_model_dir
from deepseekv32_prune.manifest import build_layer_selection
from deepseekv32_prune.rewrite import rewrite_model_directory


def test_rewrite_model_directory_keeps_dense_and_shared_weights(tmp_path) -> None:
    source_dir = build_toy_model_dir(tmp_path)
    output_dir = tmp_path / "out"
    manifest = {1: build_layer_selection(layer_idx=1, kept_expert_ids=[0, 2])}

    rewrite_model_directory(source_dir=source_dir, output_dir=output_dir, manifest=manifest)

    with safe_open(str(output_dir / "model-00001-of-00001.safetensors"), framework="pt") as f:
        keys = set(f.keys())
        assert "model.layers.0.mlp.gate_proj.weight" in keys
        assert "model.layers.1.mlp.shared_experts.gate_proj.weight" in keys
        assert "model.layers.1.mlp.experts.0.gate_proj.weight" in keys
        assert "model.layers.1.mlp.experts.1.gate_proj.weight" in keys
        assert "model.layers.1.mlp.experts.2.gate_proj.weight" not in keys


def test_rewrite_model_directory_slices_gate_and_bias(tmp_path) -> None:
    source_dir = build_toy_model_dir(tmp_path)
    output_dir = tmp_path / "out"
    manifest = {1: build_layer_selection(layer_idx=1, kept_expert_ids=[0, 2])}

    rewrite_model_directory(source_dir=source_dir, output_dir=output_dir, manifest=manifest)

    with safe_open(str(output_dir / "model-00001-of-00001.safetensors"), framework="pt") as f:
        gate = f.get_tensor("model.layers.1.mlp.gate.weight")
        bias = f.get_tensor("model.layers.1.mlp.gate.e_score_correction_bias")

    assert gate.shape[0] == 2
    assert bias.tolist() == [1.0, 3.0]

    index = json.loads((output_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    assert "model.layers.1.mlp.experts.0.gate_proj.weight" in index["weight_map"]
    assert "model.layers.1.mlp.experts.1.gate_proj.weight" in index["weight_map"]
    assert "model.layers.1.mlp.experts.2.gate_proj.weight" not in index["weight_map"]


def test_rewrite_model_directory_copies_support_files(tmp_path) -> None:
    source_dir = build_toy_model_dir(tmp_path)
    output_dir = tmp_path / "out"
    manifest = {1: build_layer_selection(layer_idx=1, kept_expert_ids=[0, 2])}

    rewrite_model_directory(source_dir=source_dir, output_dir=output_dir, manifest=manifest)

    assert (output_dir / "tokenizer.json").exists()
    assert (output_dir / "tokenizer_config.json").exists()
    assert (output_dir / "generation_config.json").exists()
    assert (output_dir / "configuration.json").exists()
    assert (output_dir / "encoding" / "sample.txt").read_text(encoding="utf-8") == "encoding"
