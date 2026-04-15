from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn
from transformers import AutoConfig
from transformers.models.deepseek_v3.modeling_deepseek_v3 import (
    DeepseekV3DecoderLayer,
    DeepseekV3MoE,
    DeepseekV3RotaryEmbedding,
    create_causal_mask,
)

from .calib_saliency import ExpertSaliencyAccumulator


@dataclass
class CalibrationBatch:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    position_ids: torch.Tensor
    hidden_states: torch.Tensor | None = None


def build_batch_tensors(
    token_batches: list[list[int]],
    pad_token_id: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_len = max(len(tokens) for tokens in token_batches)
    padded_ids = []
    attention_mask = []
    for tokens in token_batches:
        pad_width = max_len - len(tokens)
        padded_ids.append(tokens + [pad_token_id] * pad_width)
        attention_mask.append([1] * len(tokens) + [0] * pad_width)
    position_ids = [list(range(max_len)) for _ in token_batches]
    return (
        torch.tensor(padded_ids, dtype=torch.long),
        torch.tensor(attention_mask, dtype=torch.long),
        torch.tensor(position_ids, dtype=torch.long),
    )


def batch_token_ids(
    token_ids: list[list[int]],
    batch_size: int,
    pad_token_id: int,
) -> list[CalibrationBatch]:
    batches: list[CalibrationBatch] = []
    for start in range(0, len(token_ids), batch_size):
        input_ids, attention_mask, position_ids = build_batch_tensors(
            token_ids[start : start + batch_size],
            pad_token_id=pad_token_id,
        )
        batches.append(
            CalibrationBatch(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
            )
        )
    return batches


class ObservedMoE(nn.Module):
    def __init__(
        self,
        base_moe: nn.Module,
        layer_idx: int,
        accumulator: ExpertSaliencyAccumulator,
    ) -> None:
        super().__init__()
        self.config = getattr(base_moe, "config", None)
        self.experts = base_moe.experts
        self.gate = base_moe.gate
        self.shared_experts = base_moe.shared_experts
        self.layer_idx = layer_idx
        self.accumulator = accumulator

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        residuals = hidden_states
        orig_shape = hidden_states.shape
        topk_indices, topk_weights = self.gate(hidden_states)
        flat_hidden_states = hidden_states.view(-1, hidden_states.shape[-1])
        final_hidden_states = torch.zeros_like(
            flat_hidden_states, dtype=topk_weights.dtype
        )
        expert_mask = torch.nn.functional.one_hot(
            topk_indices,
            num_classes=len(self.experts),
        ).permute(2, 0, 1)

        for expert_idx, expert in enumerate(self.experts):
            mask = expert_mask[expert_idx]
            token_indices, weight_indices = torch.where(mask)
            if token_indices.numel() == 0:
                continue

            expert_weights = topk_weights[token_indices, weight_indices]
            expert_input = flat_hidden_states[token_indices]
            expert_output = expert(expert_input)
            activation_norms = expert_output.to(torch.float32).norm(dim=-1)
            self.accumulator.update(
                layer_idx=self.layer_idx,
                expert_ids=torch.full_like(token_indices, expert_idx),
                router_weights=expert_weights,
                activation_norms=activation_norms,
            )
            weighted_output = expert_output * expert_weights.unsqueeze(-1)
            final_hidden_states.index_add_(0, token_indices, weighted_output)

        hidden_states = final_hidden_states.view(*orig_shape).to(flat_hidden_states.dtype)
        hidden_states = hidden_states + self.shared_experts(residuals)
        return hidden_states


def make_observed_moe(
    base_moe: nn.Module,
    layer_idx: int,
    accumulator: ExpertSaliencyAccumulator,
) -> ObservedMoE:
    return ObservedMoE(
        base_moe=base_moe,
        layer_idx=layer_idx,
        accumulator=accumulator,
    )


class ShardedTensorLoader:
    def __init__(self, model_dir: Path) -> None:
        index_path = model_dir / "model.safetensors.index.json"
        if not index_path.exists():
            raise FileNotFoundError(f"missing model index: {index_path}")
        index = json.loads(index_path.read_text(encoding="utf-8"))
        self.model_dir = model_dir
        self.weight_map: dict[str, str] = index["weight_map"]

    def load_prefixed_state_dict(
        self,
        prefix: str,
        state_keys: list[str],
    ) -> dict[str, torch.Tensor]:
        full_names = [f"{prefix}{key}" for key in state_keys]
        missing = [name for name in full_names if name not in self.weight_map]
        if missing:
            raise ValueError(f"missing tensors for prefix {prefix}: {missing[:3]}")

        shard_to_names: dict[str, list[str]] = defaultdict(list)
        for full_name in full_names:
            shard_to_names[self.weight_map[full_name]].append(full_name)

        loaded: dict[str, torch.Tensor] = {}
        for shard_name, names in shard_to_names.items():
            with safe_open(str(self.model_dir / shard_name), framework="pt") as shard:
                for full_name in names:
                    loaded[full_name] = shard.get_tensor(full_name)

        return {key: loaded[f"{prefix}{key}"] for key in state_keys}


def load_embedding_module(
    loader: ShardedTensorLoader,
    config,
) -> nn.Embedding:
    padding_idx = getattr(config, "pad_token_id", None)
    with torch.device("meta"):
        module = nn.Embedding(config.vocab_size, config.hidden_size, padding_idx)
    state_dict = loader.load_prefixed_state_dict("model.embed_tokens.", ["weight"])
    module.load_state_dict(state_dict, assign=True)
    module.eval()
    return module


def load_decoder_layer(
    loader: ShardedTensorLoader,
    config,
    layer_idx: int,
    accumulator: ExpertSaliencyAccumulator,
) -> DeepseekV3DecoderLayer:
    with torch.device("meta"):
        layer = DeepseekV3DecoderLayer(config, layer_idx)
    state_keys = list(layer.state_dict().keys())
    state_dict = loader.load_prefixed_state_dict(
        f"model.layers.{layer_idx}.",
        state_keys,
    )
    layer.load_state_dict(state_dict, assign=True)
    if isinstance(layer.mlp, DeepseekV3MoE):
        layer.mlp = make_observed_moe(layer.mlp, layer_idx=layer_idx, accumulator=accumulator)
    layer.eval()
    return layer


def prepare_module_for_inference(
    module: nn.Module,
    device: torch.device,
    dtype: torch.dtype,
) -> nn.Module:
    # Streamed checkpoints can contain FP8 weights; cast floating tensors into the
    # chosen compute dtype so activations and weights stay aligned during matmuls.
    return module.to(device=device, dtype=dtype)


def normalize_attention_implementation(config):
    if getattr(config, "_attn_implementation", None) is None:
        config._attn_implementation = "eager"
    return config


def resolve_dtype(dtype_name: str) -> torch.dtype:
    mapping = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    if dtype_name not in mapping:
        raise ValueError(f"unsupported dtype: {dtype_name}")
    return mapping[dtype_name]


def resolve_device(device_name: str) -> torch.device:
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError(f"CUDA device requested but unavailable: {device_name}")
    if device.type == "cuda" and device.index is not None:
        if device.index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device index out of range: {device_name}")
    return device


def compute_initial_hidden_states(
    loader: ShardedTensorLoader,
    config,
    batches: list[CalibrationBatch],
    device: torch.device,
    dtype: torch.dtype,
) -> None:
    embedding = prepare_module_for_inference(
        load_embedding_module(loader, config),
        device=device,
        dtype=dtype,
    )
    try:
        for batch in batches:
            input_ids = batch.input_ids.to(device)
            with torch.inference_mode():
                hidden_states = embedding(input_ids)
            batch.hidden_states = hidden_states.cpu()
            del input_ids, hidden_states
    finally:
        del embedding
        if device.type == "cuda":
            torch.cuda.empty_cache()


def run_streaming_calibration(
    model_dir: Path,
    batches: list[CalibrationBatch],
    device_name: str,
    dtype_name: str,
    accumulator: ExpertSaliencyAccumulator,
) -> dict:
    config = AutoConfig.from_pretrained(model_dir, trust_remote_code=True)
    config = normalize_attention_implementation(config)
    device = resolve_device(device_name)
    dtype = resolve_dtype(dtype_name)
    loader = ShardedTensorLoader(model_dir)

    compute_initial_hidden_states(
        loader=loader,
        config=config,
        batches=batches,
        device=device,
        dtype=dtype,
    )

    rotary_emb = DeepseekV3RotaryEmbedding(config=config, device=device)
    for layer_idx in range(int(config.num_hidden_layers)):
        layer = prepare_module_for_inference(
            load_decoder_layer(
                loader=loader,
                config=config,
                layer_idx=layer_idx,
                accumulator=accumulator,
            ),
            device=device,
            dtype=dtype,
        )
        try:
            for batch in batches:
                if batch.hidden_states is None:
                    raise ValueError("batch hidden_states were not initialized")
                hidden_states = batch.hidden_states.to(device=device, dtype=dtype)
                attention_mask = batch.attention_mask.to(device)
                position_ids = batch.position_ids.to(device)
                cache_position = torch.arange(
                    hidden_states.shape[1],
                    device=device,
                    dtype=torch.long,
                )
                causal_mask = create_causal_mask(
                    config=config,
                    input_embeds=hidden_states,
                    attention_mask=attention_mask,
                    cache_position=cache_position,
                    past_key_values=None,
                    position_ids=position_ids,
                )
                position_embeddings = rotary_emb(hidden_states, position_ids)
                with torch.inference_mode():
                    hidden_states = layer(
                        hidden_states,
                        attention_mask=causal_mask,
                        position_ids=position_ids,
                        past_key_values=None,
                        cache_position=cache_position,
                        position_embeddings=position_embeddings,
                        use_cache=False,
                    )
                batch.hidden_states = hidden_states.cpu()
                del (
                    hidden_states,
                    attention_mask,
                    position_ids,
                    cache_position,
                    causal_mask,
                    position_embeddings,
                )
        finally:
            del layer
            if device.type == "cuda":
                torch.cuda.empty_cache()

    return config.to_dict()
