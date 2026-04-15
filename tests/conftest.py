from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import save_file


TOY_CONFIG = {
    "architectures": ["DeepseekV32ForCausalLM"],
    "first_k_dense_replace": 1,
    "n_routed_experts": 4,
    "n_shared_experts": 1,
    "n_group": 2,
    "topk_group": 2,
    "num_experts_per_tok": 2,
    "num_hidden_layers": 2,
}


def build_toy_model_dir(root: Path) -> Path:
    model_dir = root / "toy-model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps(TOY_CONFIG), encoding="utf-8")
    (model_dir / "configuration.json").write_text("{}", encoding="utf-8")
    (model_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    (model_dir / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    (model_dir / "generation_config.json").write_text("{}", encoding="utf-8")
    encoding_dir = model_dir / "encoding"
    encoding_dir.mkdir()
    (encoding_dir / "sample.txt").write_text("encoding", encoding="utf-8")

    shard = model_dir / "model-00001-of-00001.safetensors"
    tensors = {
        "model.layers.0.mlp.gate_proj.weight": torch.ones(2, 2),
        "model.layers.1.mlp.gate.weight": torch.tensor(
            [[10.0, 0.0], [8.0, 0.0], [9.0, 0.0], [7.0, 0.0]],
            dtype=torch.float32,
        ),
        "model.layers.1.mlp.gate.e_score_correction_bias": torch.tensor(
            [1.0, 2.0, 3.0, 4.0], dtype=torch.float32
        ),
        "model.layers.1.mlp.shared_experts.gate_proj.weight": torch.full((2, 2), 5.0),
        "model.layers.1.mlp.experts.0.gate_proj.weight": torch.full((2, 2), 1.0),
        "model.layers.1.mlp.experts.0.up_proj.weight": torch.full((2, 2), 1.0),
        "model.layers.1.mlp.experts.0.down_proj.weight": torch.full((2, 2), 1.0),
        "model.layers.1.mlp.experts.1.gate_proj.weight": torch.full((2, 2), 5.0),
        "model.layers.1.mlp.experts.1.up_proj.weight": torch.full((2, 2), 5.0),
        "model.layers.1.mlp.experts.1.down_proj.weight": torch.full((2, 2), 5.0),
        "model.layers.1.mlp.experts.2.gate_proj.weight": torch.full((2, 2), 1.0),
        "model.layers.1.mlp.experts.2.up_proj.weight": torch.full((2, 2), 1.0),
        "model.layers.1.mlp.experts.2.down_proj.weight": torch.full((2, 2), 1.0),
        "model.layers.1.mlp.experts.3.gate_proj.weight": torch.full((2, 2), 4.0),
        "model.layers.1.mlp.experts.3.up_proj.weight": torch.full((2, 2), 4.0),
        "model.layers.1.mlp.experts.3.down_proj.weight": torch.full((2, 2), 4.0),
    }
    save_file(tensors, str(shard))

    weight_map = {key: shard.name for key in tensors}
    (model_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map}),
        encoding="utf-8",
    )
    return model_dir
