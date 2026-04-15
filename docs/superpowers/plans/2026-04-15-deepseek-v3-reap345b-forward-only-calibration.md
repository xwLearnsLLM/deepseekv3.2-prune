# DeepSeek-V3 REAP-345B Forward-Only Calibration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a single-GPU, forward-only calibration pipeline for `DeepSeek-V3.2-REAP-345B-A37B` that produces expert saliency and a pruning manifest without touching existing pruning entrypoints.

**Architecture:** Keep calibration separate from pruning. Read `jsonl` samples, encode them with the official DeepSeek chat encoder, run layer-streamed prefill through official `transformers` DeepSeek-V3 modules, accumulate REAP-style expert statistics in observed MoE layers, and export saliency plus manifest artifacts.

**Tech Stack:** Python 3, PyTorch, Transformers, safetensors, pytest

---

### Task 1: Add calibration data and saliency tests

**Files:**
- Create: `tests/test_calib_data.py`
- Create: `tests/test_calib_saliency.py`
- Create: `deepseekv32_prune/calib_data.py`
- Create: `deepseekv32_prune/calib_saliency.py`
- Reference: `deepseekv32_prune/manifest.py`
- Reference: `deepseekv32_prune/selection.py`

- [ ] **Step 1: Write the failing tests**

```python
from __future__ import annotations

import json

import torch

from deepseekv32_prune.calib_data import load_calibration_records
from deepseekv32_prune.calib_saliency import (
    ExpertSaliencyAccumulator,
    build_manifest_from_saliency,
)


def test_load_calibration_records_accepts_prompt_and_messages(tmp_path) -> None:
    data_path = tmp_path / "samples.jsonl"
    data_path.write_text(
        "\n".join(
            [
                json.dumps({"prompt": "hello"}),
                json.dumps({"messages": [{"role": "user", "content": "hi"}]}),
                json.dumps({"input": "fallback"}),
            ]
        ),
        encoding="utf-8",
    )

    records = load_calibration_records(data_path, max_samples=2)

    assert [record.kind for record in records] == ["prompt", "messages"]
    assert records[0].prompt == "hello"
    assert records[1].messages == [{"role": "user", "content": "hi"}]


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
```

- [ ] **Step 2: Run the new tests and verify they fail**

Run: `cd /root/wangxuan/deepseekv3.2-prune && python3 -m pytest tests/test_calib_data.py tests/test_calib_saliency.py -q`
Expected: FAIL with `ModuleNotFoundError` for the new calibration modules

- [ ] **Step 3: Implement the minimal data and saliency modules**

```python
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class CalibrationRecord:
    kind: str
    prompt: str | None = None
    messages: list[dict] | None = None


def load_calibration_records(path: Path, max_samples: int | None = None) -> list[CalibrationRecord]:
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            data = json.loads(line)
            if "prompt" in data:
                records.append(CalibrationRecord(kind="prompt", prompt=data["prompt"]))
            elif "messages" in data:
                records.append(CalibrationRecord(kind="messages", messages=data["messages"]))
            elif "input" in data:
                records.append(CalibrationRecord(kind="prompt", prompt=data["input"]))
            else:
                raise ValueError("each record must contain prompt, messages, or input")
            if max_samples is not None and len(records) >= max_samples:
                break
    return records
```

```python
from __future__ import annotations

from collections import defaultdict

import torch

from .manifest import LayerSelection, build_layer_selection
from .selection import build_group_ranges


class ExpertSaliencyAccumulator:
    def __init__(self) -> None:
        self._stats = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))

    def update(self, layer_idx: int, expert_ids: torch.Tensor, router_weights: torch.Tensor, activation_norms: torch.Tensor) -> None:
        reap_scores = router_weights.to(torch.float32) * activation_norms.to(torch.float32)
        for expert_id, router_weight, activation_norm, reap_score in zip(expert_ids.tolist(), router_weights.tolist(), activation_norms.tolist(), reap_scores.tolist()):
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

    def final_scores(self) -> dict[int, dict[int, float]]:
        return {
            layer_idx: {
                expert_id: stats["reap_score_sum"] / max(stats["selected_token_count"], 1.0)
                for expert_id, stats in experts.items()
            }
            for layer_idx, experts in self._stats.items()
        }


def build_manifest_from_saliency(layer_scores: dict[int, dict[int, float]], num_groups: int, experts_per_group_to_keep: int) -> dict[int, LayerSelection]:
    manifest = {}
    for layer_idx, score_map in layer_scores.items():
        max_expert_id = max(score_map) + 1
        kept = []
        for group_range in build_group_ranges(max_expert_id, num_groups):
            ranked = sorted(group_range, key=lambda idx: score_map.get(idx, float("-inf")), reverse=True)
            kept.extend(ranked[:experts_per_group_to_keep])
        manifest[layer_idx] = build_layer_selection(layer_idx=layer_idx, kept_expert_ids=kept)
    return manifest
```

- [ ] **Step 4: Re-run the tests**

Run: `cd /root/wangxuan/deepseekv3.2-prune && python3 -m pytest tests/test_calib_data.py tests/test_calib_saliency.py -q`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tests/test_calib_data.py tests/test_calib_saliency.py deepseekv32_prune/calib_data.py deepseekv32_prune/calib_saliency.py
git commit -m "feat: add calibration data and saliency helpers"
```

### Task 2: Add encoding and streaming-module tests

**Files:**
- Create: `tests/test_calib_encode.py`
- Create: `tests/test_calib_streaming.py`
- Create: `deepseekv32_prune/calib_encode.py`
- Create: `deepseekv32_prune/calib_streaming.py`
- Reference: `run_vllm/run.py`

- [ ] **Step 1: Write the failing tests**

```python
from __future__ import annotations

from pathlib import Path

import torch

from deepseekv32_prune.calib_data import CalibrationRecord
from deepseekv32_prune.calib_encode import encode_records
from deepseekv32_prune.calib_streaming import build_batch_tensors, make_observed_moe


def test_encode_records_wraps_prompt_in_user_message() -> None:
    captured = []

    def fake_encode_messages(messages, **kwargs):
        captured.append((messages, kwargs))
        return "PROMPT"

    class FakeTokenizer:
        def encode(self, text, add_special_tokens=False):
            assert text == "PROMPT"
            assert add_special_tokens is False
            return [11, 12]

    token_ids = encode_records(
        [CalibrationRecord(kind="prompt", prompt="hello")],
        tokenizer=FakeTokenizer(),
        encode_messages_fn=fake_encode_messages,
        max_seq_len=8,
    )

    assert token_ids == [[11, 12]]
    assert captured[0][0] == [{"role": "user", "content": "hello"}]


def test_build_batch_tensors_right_pads_sequences() -> None:
    input_ids, attention_mask, position_ids = build_batch_tensors(
        [[1, 2, 3], [4, 5]],
        pad_token_id=0,
    )

    assert input_ids.tolist() == [[1, 2, 3], [4, 5, 0]]
    assert attention_mask.tolist() == [[1, 1, 1], [1, 1, 0]]
    assert position_ids.tolist() == [[0, 1, 2], [0, 1, 2]]


def test_make_observed_moe_updates_accumulator() -> None:
    class ToyExpert(torch.nn.Module):
        def forward(self, x):
            return x * 2

    class ToyGate(torch.nn.Module):
        def forward(self, hidden_states):
            return torch.tensor([[0, 1]]), torch.tensor([[0.25, 0.75]])

    class ToyShared(torch.nn.Module):
        def forward(self, x):
            return torch.zeros_like(x)

    class ToyMoE(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.experts = torch.nn.ModuleList([ToyExpert(), ToyExpert()])
            self.gate = ToyGate()
            self.shared_experts = ToyShared()

    from deepseekv32_prune.calib_saliency import ExpertSaliencyAccumulator

    acc = ExpertSaliencyAccumulator()
    moe = make_observed_moe(ToyMoE(), layer_idx=3, accumulator=acc)
    hidden = torch.tensor([[[3.0, 4.0]]])
    _ = moe(hidden)

    scores = acc.final_scores()
    assert 3 in scores
    assert 0 in scores[3]
    assert 1 in scores[3]
```

- [ ] **Step 2: Run the new tests and verify they fail**

Run: `cd /root/wangxuan/deepseekv3.2-prune && python3 -m pytest tests/test_calib_encode.py tests/test_calib_streaming.py -q`
Expected: FAIL with missing module errors

- [ ] **Step 3: Implement the minimal encoding and observer helpers**

```python
def encode_records(records, tokenizer, encode_messages_fn, max_seq_len):
    token_batches = []
    for record in records:
        messages = record.messages if record.kind == "messages" else [{"role": "user", "content": record.prompt}]
        prompt_text = encode_messages_fn(messages, thinking_mode="chat", drop_thinking=True, add_default_bos_token=True)
        token_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
        if not token_ids:
            raise ValueError("encoded record produced empty token ids")
        if len(token_ids) > max_seq_len:
            raise ValueError("encoded record exceeds max_seq_len")
        token_batches.append(token_ids)
    return token_batches
```

```python
def build_batch_tensors(token_batches, pad_token_id):
    max_len = max(len(tokens) for tokens in token_batches)
    input_ids = []
    attention_mask = []
    for tokens in token_batches:
        pad = max_len - len(tokens)
        input_ids.append(tokens + [pad_token_id] * pad)
        attention_mask.append([1] * len(tokens) + [0] * pad)
    position_ids = [list(range(max_len)) for _ in token_batches]
    return (
        torch.tensor(input_ids, dtype=torch.long),
        torch.tensor(attention_mask, dtype=torch.long),
        torch.tensor(position_ids, dtype=torch.long),
    )
```

- [ ] **Step 4: Re-run the tests**

Run: `cd /root/wangxuan/deepseekv3.2-prune && python3 -m pytest tests/test_calib_encode.py tests/test_calib_streaming.py -q`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tests/test_calib_encode.py tests/test_calib_streaming.py deepseekv32_prune/calib_encode.py deepseekv32_prune/calib_streaming.py
git commit -m "feat: add calibration encoding and observer helpers"
```

### Task 3: Add the calibration CLI, report output, and documentation

**Files:**
- Create: `tests/test_calib_cli.py`
- Create: `deepseekv32_prune/calib_cli.py`
- Create: `scripts/calibrate_deepseek_v3_reap345b.py`
- Modify: `docs/how-to-run-pruner.md`

- [ ] **Step 1: Write the failing CLI test**

```python
from __future__ import annotations

import json

import pytest

from deepseekv32_prune.calib_cli import build_parser


def test_calib_cli_parser_accepts_required_arguments() -> None:
    args = build_parser().parse_args(
        [
            "--model-dir",
            "/home/models/DeepSeek-V3.2-REAP-345B-A37B",
            "--data-jsonl",
            "/tmp/calib.jsonl",
            "--output-dir",
            "/tmp/out",
            "--target-routed-experts",
            "64",
            "--experts-per-group-to-keep",
            "8",
        ]
    )

    assert args.target_routed_experts == 64
    assert args.experts_per_group_to_keep == 8
    assert args.device.startswith("cuda")
```

- [ ] **Step 2: Run the CLI test and verify it fails**

Run: `cd /root/wangxuan/deepseekv3.2-prune && python3 -m pytest tests/test_calib_cli.py -q`
Expected: FAIL with `ModuleNotFoundError` for `calib_cli`

- [ ] **Step 3: Implement the CLI, script wrapper, and docs**

```python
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
```

```python
#!/usr/bin/env python3
from deepseekv32_prune.calib_cli import main


if __name__ == "__main__":
    raise SystemExit(main())
```

```markdown
## Forward-Only Calibration Command

python3 scripts/calibrate_deepseek_v3_reap345b.py \
  --model-dir /home/models/DeepSeek-V3.2-REAP-345B-A37B \
  --data-jsonl /path/to/calib.jsonl \
  --output-dir /root/wangxuan/deepseekv3.2-prune/artifacts/reap345b-calib \
  --target-routed-experts 64 \
  --experts-per-group-to-keep 8 \
  --max-samples 128 \
  --batch-size 4 \
  --max-seq-len 1024 \
  --device cuda:1
```

- [ ] **Step 4: Run the focused test, then the full suite**

Run: `cd /root/wangxuan/deepseekv3.2-prune && python3 -m pytest tests/test_calib_cli.py -q`
Expected: PASS

Run: `cd /root/wangxuan/deepseekv3.2-prune && python3 -m pytest tests -q`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tests/test_calib_cli.py deepseekv32_prune/calib_cli.py scripts/calibrate_deepseek_v3_reap345b.py docs/how-to-run-pruner.md
git commit -m "feat: add forward-only calibration cli"
```
