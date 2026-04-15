# DeepSeek-V3.2 16-Expert Pruning Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a local pruning toolchain that rewrites DeepSeek-V3.2 into a 16-routed-expert-per-MoE-layer checkpoint, emits a manifest/report, and is ready for user-run vLLM validation on 2xH20.

**Architecture:** The toolchain lives entirely inside `deepseekv3.2-prune` and treats `/home/models/DeepSeek-V3.2` as read-only input. The package is split into selection, config validation, checkpoint rewrite, report generation, and CLI layers so the risky shard rewrite logic can be tested on toy safetensors fixtures before touching the full model. The default path avoids modifying system `vllm`; it only prepares outputs and operator commands.

**Tech Stack:** Python 3, `pytest`, `torch`, `safetensors`, standard library `json`/`pathlib`/`argparse`/`dataclasses`/`shutil`/`re`.

---

## File Structure

This workspace is not currently a git repository, so commit steps are intentionally omitted.

**Create:**
- `deepseekv32_prune/__init__.py` — package exports and version marker.
- `deepseekv32_prune/manifest.py` — dataclasses and manifest validation helpers.
- `deepseekv32_prune/selection.py` — default grouped 16-expert selection logic.
- `deepseekv32_prune/config_ops.py` — config rewrite and routing constraint validation.
- `deepseekv32_prune/rewrite.py` — checkpoint/index rewrite, support-file copy, output validation.
- `deepseekv32_prune/report.py` — manifest JSON and markdown report writers.
- `deepseekv32_prune/cli.py` — program entrypoint used by tests and shell wrapper.
- `scripts/prune_deepseek_v32.py` — executable wrapper for the CLI.
- `tests/conftest.py` — toy-model fixture builder for config/index/shard inputs.
- `tests/test_selection.py` — selection and manifest unit tests.
- `tests/test_config_ops.py` — config rewrite, routing invariants, and manifest-consistency tests.
- `tests/test_rewrite.py` — shard/index rewrite and support-file copy tests on toy safetensors.
- `tests/test_cli.py` — end-to-end pruning test on a toy model directory.
- `docs/how-to-run-pruner.md` — operator commands for pruning and user-run vLLM validation.

**Reuse without modification:**
- `docs/superpowers/specs/2026-04-14-deepseek-v32-16-expert-pruning-design.md`
- `任务.txt`

### Task 1: Selection Core And Manifest Types

**Files:**
- Create: `deepseekv32_prune/__init__.py`
- Create: `deepseekv32_prune/manifest.py`
- Create: `deepseekv32_prune/selection.py`
- Test: `tests/test_selection.py`

- [ ] **Step 1: Write the failing selection tests**

```python
# tests/test_selection.py
from __future__ import annotations

import pytest
import torch

from deepseekv32_prune.manifest import build_layer_selection
from deepseekv32_prune.selection import (
    build_group_ranges,
    select_top_experts_by_group_norm,
    selection_from_gate,
)


def test_build_group_ranges_even_split() -> None:
    assert build_group_ranges(num_experts=16, num_groups=4) == [
        range(0, 4),
        range(4, 8),
        range(8, 12),
        range(12, 16),
    ]


def test_select_top_experts_by_group_norm_picks_two_per_group() -> None:
    gate = torch.tensor(
        [
            [9.0, 0.0],
            [8.0, 0.0],
            [1.0, 0.0],
            [0.5, 0.0],
            [7.0, 0.0],
            [6.0, 0.0],
            [0.4, 0.0],
            [0.1, 0.0],
        ],
        dtype=torch.float32,
    )

    kept = select_top_experts_by_group_norm(
        gate_weight=gate,
        num_groups=2,
        experts_per_group_to_keep=2,
    )

    assert kept == [0, 1, 4, 5]


def test_selection_from_gate_builds_old_to_new_mapping() -> None:
    gate = torch.tensor(
        [[10.0], [9.0], [2.0], [1.0], [8.0], [7.0], [0.5], [0.2]],
        dtype=torch.float32,
    )

    selection = selection_from_gate(
        layer_idx=3,
        gate_weight=gate,
        num_groups=2,
        experts_per_group_to_keep=2,
    )

    assert selection.layer_idx == 3
    assert selection.kept_expert_ids == [0, 1, 4, 5]
    assert selection.new_to_old == {0: 0, 1: 1, 2: 4, 3: 5}
    assert selection.old_to_new == {0: 0, 1: 1, 4: 2, 5: 3}


def test_build_layer_selection_rejects_duplicate_ids() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        build_layer_selection(layer_idx=7, kept_expert_ids=[1, 1, 3, 4])
```

- [ ] **Step 2: Run the test file to verify it fails**

Run: `pytest tests/test_selection.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'deepseekv32_prune'`

- [ ] **Step 3: Write the minimal manifest and selection implementation**

```python
# deepseekv32_prune/manifest.py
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
```

```python
# deepseekv32_prune/selection.py
from __future__ import annotations

import torch

from .manifest import build_layer_selection


def build_group_ranges(num_experts: int, num_groups: int) -> list[range]:
    if num_experts % num_groups != 0:
        raise ValueError("num_experts must be divisible by num_groups")
    width = num_experts // num_groups
    return [range(group * width, (group + 1) * width) for group in range(num_groups)]


def select_top_experts_by_group_norm(
    gate_weight: torch.Tensor,
    num_groups: int,
    experts_per_group_to_keep: int,
) -> list[int]:
    norms = gate_weight.to(torch.float32).norm(dim=1)
    kept: list[int] = []
    for group_range in build_group_ranges(gate_weight.shape[0], num_groups):
        group_ids = list(group_range)
        ranked = sorted(group_ids, key=lambda idx: float(norms[idx]), reverse=True)
        kept.extend(ranked[:experts_per_group_to_keep])
    return kept


def selection_from_gate(
    layer_idx: int,
    gate_weight: torch.Tensor,
    num_groups: int,
    experts_per_group_to_keep: int,
):
    kept_expert_ids = select_top_experts_by_group_norm(
        gate_weight=gate_weight,
        num_groups=num_groups,
        experts_per_group_to_keep=experts_per_group_to_keep,
    )
    return build_layer_selection(layer_idx=layer_idx, kept_expert_ids=kept_expert_ids)
```

```python
# deepseekv32_prune/__init__.py
__all__ = ["__version__"]
__version__ = "0.1.0"
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `pytest tests/test_selection.py -q`
Expected: `4 passed`

### Task 2: Config Rewrite, Routing Invariants, And Manifest Consistency

**Files:**
- Create: `deepseekv32_prune/config_ops.py`
- Test: `tests/test_config_ops.py`

- [ ] **Step 1: Write the failing config and manifest-consistency tests**

```python
# tests/test_config_ops.py
from __future__ import annotations

import pytest

from deepseekv32_prune.config_ops import (
    rewrite_config_for_pruning,
    validate_layer_selections,
    validate_routing_config,
)
from deepseekv32_prune.manifest import build_layer_selection


def test_rewrite_config_only_changes_routed_expert_count() -> None:
    source = {
        "n_routed_experts": 256,
        "n_group": 8,
        "topk_group": 4,
        "num_experts_per_tok": 8,
        "first_k_dense_replace": 3,
    }

    updated = rewrite_config_for_pruning(source, target_routed_experts=16)

    assert updated["n_routed_experts"] == 16
    assert updated["n_group"] == 8
    assert updated["topk_group"] == 4
    assert updated["num_experts_per_tok"] == 8
    assert source["n_routed_experts"] == 256


def test_validate_routing_config_accepts_pruned_grouped_topk_shape() -> None:
    validate_routing_config(
        {
            "n_routed_experts": 16,
            "n_group": 8,
            "topk_group": 4,
            "num_experts_per_tok": 8,
        }
    )


def test_validate_routing_config_rejects_too_many_selected_experts() -> None:
    with pytest.raises(ValueError, match="grouped-topk capacity"):
        validate_routing_config(
            {
                "n_routed_experts": 16,
                "n_group": 8,
                "topk_group": 2,
                "num_experts_per_tok": 8,
            }
        )


def test_validate_layer_selections_requires_uniform_count() -> None:
    manifest = {
        3: build_layer_selection(layer_idx=3, kept_expert_ids=[0, 1, 2, 3]),
        4: build_layer_selection(layer_idx=4, kept_expert_ids=[0, 1]),
    }

    with pytest.raises(ValueError, match="same number of experts"):
        validate_layer_selections(manifest, target_routed_experts=4)
```

- [ ] **Step 2: Run the test file to verify it fails**

Run: `pytest tests/test_config_ops.py -q`
Expected: FAIL with `ModuleNotFoundError` or missing symbol errors for `config_ops`

- [ ] **Step 3: Implement config rewrite and invariant checks**

```python
# deepseekv32_prune/config_ops.py
from __future__ import annotations

from copy import deepcopy

from .manifest import LayerSelection


def rewrite_config_for_pruning(source_config: dict, target_routed_experts: int) -> dict:
    updated = deepcopy(source_config)
    updated["n_routed_experts"] = target_routed_experts
    validate_routing_config(updated)
    return updated


def validate_routing_config(config: dict) -> None:
    n_routed_experts = int(config["n_routed_experts"])
    n_group = int(config["n_group"])
    topk_group = int(config["topk_group"])
    num_experts_per_tok = int(config["num_experts_per_tok"])

    if n_routed_experts % n_group != 0:
        raise ValueError("n_routed_experts must be divisible by n_group")
    if topk_group > n_group:
        raise ValueError("topk_group must be <= n_group")
    if num_experts_per_tok > n_routed_experts:
        raise ValueError("num_experts_per_tok must be <= n_routed_experts")

    experts_per_group = n_routed_experts // n_group
    if num_experts_per_tok > topk_group * experts_per_group:
        raise ValueError("num_experts_per_tok exceeds the grouped-topk capacity after pruning")


def validate_layer_selections(manifest: dict[int, LayerSelection], target_routed_experts: int) -> None:
    counts = {len(selection.kept_expert_ids) for selection in manifest.values()}
    if counts != {target_routed_experts}:
        raise ValueError("all MoE layers must keep the same number of experts")
    for layer_idx, selection in manifest.items():
        if len(selection.old_to_new) != len(selection.kept_expert_ids):
            raise ValueError(f"layer {layer_idx} has duplicate expert ids")
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `pytest tests/test_config_ops.py -q`
Expected: `4 passed`

### Task 3: Toy Checkpoint Rewrite Engine And Output Validation

**Files:**
- Create: `tests/conftest.py`
- Create: `deepseekv32_prune/rewrite.py`
- Test: `tests/test_rewrite.py`

- [ ] **Step 1: Write a toy-model fixture and failing rewrite tests**

```python
# tests/conftest.py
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
    "topk_group": 1,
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
        "model.layers.1.mlp.experts.0.gate_proj.weight": torch.full((2, 2), 10.0),
        "model.layers.1.mlp.experts.1.gate_proj.weight": torch.full((2, 2), 11.0),
        "model.layers.1.mlp.experts.2.gate_proj.weight": torch.full((2, 2), 12.0),
        "model.layers.1.mlp.experts.3.gate_proj.weight": torch.full((2, 2), 13.0),
    }
    save_file(tensors, str(shard))

    weight_map = {key: shard.name for key in tensors}
    (model_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map}),
        encoding="utf-8",
    )
    return model_dir
```

```python
# tests/test_rewrite.py
from __future__ import annotations

import json

from safetensors import safe_open

from deepseekv32_prune.manifest import build_layer_selection
from deepseekv32_prune.rewrite import rewrite_model_directory
from tests.conftest import build_toy_model_dir


def test_rewrite_model_directory_keeps_dense_and_shared_weights(tmp_path) -> None:
    source_dir = build_toy_model_dir(tmp_path)
    output_dir = tmp_path / "out"
    manifest = {1: build_layer_selection(layer_idx=1, kept_expert_ids=[0, 2])}

    rewrite_model_directory(source_dir=source_dir, output_dir=output_dir, manifest=manifest)

    with safe_open(str(output_dir / "model-00001-of-00001.safetensors"), framework="pt") as f:
        assert "model.layers.0.mlp.gate_proj.weight" in f.keys()
        assert "model.layers.1.mlp.shared_experts.gate_proj.weight" in f.keys()
        assert "model.layers.1.mlp.experts.0.gate_proj.weight" in f.keys()
        assert "model.layers.1.mlp.experts.1.gate_proj.weight" in f.keys()
        assert "model.layers.1.mlp.experts.2.gate_proj.weight" not in f.keys()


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
```

- [ ] **Step 2: Run the rewrite tests to verify they fail**

Run: `pytest tests/test_rewrite.py -q`
Expected: FAIL with missing `rewrite_model_directory`

- [ ] **Step 3: Implement the checkpoint rewrite engine, support-file copy, and output validation**

```python
# deepseekv32_prune/rewrite.py
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file

from .manifest import LayerSelection


EXPERT_RE = re.compile(r"^model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(.+)$")
GATE_RE = re.compile(r"^model\.layers\.(\d+)\.mlp\.gate\.weight$")
BIAS_RE = re.compile(r"^model\.layers\.(\d+)\.mlp\.gate\.e_score_correction_bias$")


def rewrite_model_directory(source_dir: Path, output_dir: Path, manifest: dict[int, LayerSelection]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    index = json.loads((source_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map = index["weight_map"]
    shard_names = sorted(set(weight_map.values()))
    new_weight_map: dict[str, str] = {}

    for shard_name in shard_names:
        shard_tensors = {}
        with safe_open(str(source_dir / shard_name), framework="pt") as f:
            for name in f.keys():
                tensor = f.get_tensor(name)
                rewritten = rewrite_tensor(name=name, tensor=tensor, manifest=manifest)
                if rewritten is None:
                    continue
                new_name, new_tensor = rewritten
                shard_tensors[new_name] = new_tensor
                new_weight_map[new_name] = shard_name
        save_file(shard_tensors, str(output_dir / shard_name))

    copy_support_files(source_dir=source_dir, output_dir=output_dir)
    validate_output_layout(output_dir=output_dir, weight_map=new_weight_map)
    (output_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": index.get("metadata", {}), "weight_map": new_weight_map}, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def copy_support_files(source_dir: Path, output_dir: Path) -> None:
    for extra_name in [
        "tokenizer.json",
        "tokenizer_config.json",
        "generation_config.json",
        "configuration.json",
    ]:
        source_path = source_dir / extra_name
        if source_path.exists():
            shutil.copy2(source_path, output_dir / extra_name)
    if (source_dir / "encoding").exists():
        shutil.copytree(source_dir / "encoding", output_dir / "encoding", dirs_exist_ok=True)


def validate_output_layout(output_dir: Path, weight_map: dict[str, str]) -> None:
    for weight_name, shard_name in weight_map.items():
        if not (output_dir / shard_name).exists():
            raise ValueError(f"missing shard for {weight_name}: {shard_name}")
    if not (output_dir / "model.safetensors.index.json").parent.exists():
        raise ValueError("output directory was not created")


def rewrite_tensor(name: str, tensor, manifest: dict[int, LayerSelection]):
    expert_match = EXPERT_RE.match(name)
    if expert_match:
        layer_idx = int(expert_match.group(1))
        old_expert_id = int(expert_match.group(2))
        suffix = expert_match.group(3)
        selection = manifest.get(layer_idx)
        if selection is None or old_expert_id not in selection.old_to_new:
            return None
        new_expert_id = selection.old_to_new[old_expert_id]
        return f"model.layers.{layer_idx}.mlp.experts.{new_expert_id}.{suffix}", tensor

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
```

- [ ] **Step 4: Run the rewrite tests to verify they pass**

Run: `pytest tests/test_rewrite.py -q`
Expected: `3 passed`

### Task 4: CLI, Config Rewrite Integration, And Report Output

**Files:**
- Create: `deepseekv32_prune/report.py`
- Create: `deepseekv32_prune/cli.py`
- Create: `scripts/prune_deepseek_v32.py`
- Test: `tests/test_cli.py`

- [ ] **Step 1: Write the failing CLI integration test**

```python
# tests/test_cli.py
from __future__ import annotations

import json

from deepseekv32_prune.cli import main
from tests.conftest import build_toy_model_dir


def test_main_prunes_toy_model_and_writes_report(tmp_path) -> None:
    source_dir = build_toy_model_dir(tmp_path)
    output_dir = tmp_path / "pruned"

    exit_code = main(
        [
            "--input-model-dir",
            str(source_dir),
            "--output-dir",
            str(output_dir),
            "--target-routed-experts",
            "2",
            "--experts-per-group-to-keep",
            "1",
        ]
    )

    assert exit_code == 0
    assert (output_dir / "config.json").exists()
    assert (output_dir / "prune_manifest.json").exists()
    assert (output_dir / "prune_report.md").exists()

    config = json.loads((output_dir / "config.json").read_text(encoding="utf-8"))
    assert config["n_routed_experts"] == 2
```

- [ ] **Step 2: Run the CLI test to verify it fails**

Run: `pytest tests/test_cli.py -q`
Expected: FAIL with missing `main` or missing report files

- [ ] **Step 3: Implement report generation and the CLI entrypoint**

```python
# deepseekv32_prune/report.py
from __future__ import annotations

import json
from pathlib import Path

from .manifest import LayerSelection


def write_manifest_json(path: Path, manifest: dict[int, LayerSelection]) -> None:
    payload = {
        str(layer_idx): {
            "kept_expert_ids": selection.kept_expert_ids,
            "new_to_old": selection.new_to_old,
        }
        for layer_idx, selection in sorted(manifest.items())
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def write_report_markdown(
    path: Path,
    source_dir: Path,
    output_dir: Path,
    manifest: dict[int, LayerSelection],
    target_routed_experts: int,
) -> None:
    lines = [
        "# DeepSeek-V3.2 Prune Report",
        "",
        f"- Source: `{source_dir}`",
        f"- Output: `{output_dir}`",
        f"- Target routed experts: `{target_routed_experts}`",
        "",
        "## Layer Selections",
    ]
    for layer_idx, selection in sorted(manifest.items()):
        lines.append(f"- Layer {layer_idx}: {selection.kept_expert_ids}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
```

```python
# deepseekv32_prune/cli.py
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
    weight_index = json.loads((source_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]

    manifest = {}
    first_moe_layer = int(config["first_k_dense_replace"])
    num_groups = int(config["n_group"])

    for layer_idx in range(first_moe_layer, int(config.get("num_hidden_layers", first_moe_layer))):
        gate_name = f"model.layers.{layer_idx}.mlp.gate.weight"
        if gate_name not in weight_index:
            continue
        shard_name = weight_index[gate_name]
        with safe_open(str(source_dir / shard_name), framework="pt") as f:
            gate_weight = f.get_tensor(gate_name)
        manifest[layer_idx] = selection_from_gate(
            layer_idx=layer_idx,
            gate_weight=gate_weight,
            num_groups=num_groups,
            experts_per_group_to_keep=args.experts_per_group_to_keep,
        )

    validate_layer_selections(manifest, target_routed_experts=args.target_routed_experts)
    rewrite_model_directory(source_dir=source_dir, output_dir=output_dir, manifest=manifest)
    pruned_config = rewrite_config_for_pruning(config, args.target_routed_experts)
    (output_dir / "config.json").write_text(json.dumps(pruned_config, indent=2, sort_keys=True), encoding="utf-8")
    write_manifest_json(output_dir / "prune_manifest.json", manifest)
    write_report_markdown(output_dir / "prune_report.md", source_dir, output_dir, manifest, args.target_routed_experts)
    return 0
```

```python
# scripts/prune_deepseek_v32.py
from deepseekv32_prune.cli import main


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 4: Run the CLI test to verify it passes**

Run: `pytest tests/test_cli.py -q`
Expected: `1 passed`

### Task 5: Operator Runbook And Final Verification

**Files:**
- Create: `docs/how-to-run-pruner.md`
- Test: `tests/test_selection.py`
- Test: `tests/test_config_ops.py`
- Test: `tests/test_rewrite.py`
- Test: `tests/test_cli.py`

- [ ] **Step 1: Add the operator runbook with exact prune and vLLM commands**

````markdown
# How To Run The DeepSeek-V3.2 Pruner

## Prune Command

```bash
python3 scripts/prune_deepseek_v32.py \
  --input-model-dir /home/models/DeepSeek-V3.2 \
  --output-dir /root/wangxuan/deepseekv3.2-prune/artifacts/deepseek-v32-pruned-16e \
  --target-routed-experts 16 \
  --experts-per-group-to-keep 2
```

## Expected Outputs

- `config.json`
- `configuration.json`
- `model.safetensors.index.json`
- safetensors shards
- `encoding/`
- `prune_manifest.json`
- `prune_report.md`

## vLLM Offline Validation Command

```bash
CUDA_VISIBLE_DEVICES=0,1 python3 -m vllm.entrypoints.openai.api_server \
  --model /root/wangxuan/deepseekv3.2-prune/artifacts/deepseek-v32-pruned-16e \
  --served-model-name deepseek-v32-pruned-16e \
  --tokenizer-mode deepseek_v32 \
  --tensor-parallel-size 2 \
  --max-model-len 4096
```
````

- [ ] **Step 2: Run the full Python test suite**

Run: `pytest tests -q`
Expected: `12 passed`

- [ ] **Step 3: Run a syntax-only verification pass**

Run: `python3 -m py_compile deepseekv32_prune/*.py scripts/prune_deepseek_v32.py`
Expected: no output

