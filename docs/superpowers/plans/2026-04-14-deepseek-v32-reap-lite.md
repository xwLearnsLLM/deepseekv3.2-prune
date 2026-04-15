# DeepSeek-V3.2 REAP-lite Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a new REAP-lite pruning entrypoint that keeps the existing gate-norm path untouched while selecting experts with a stronger static proxy score.

**Architecture:** Keep the current pruning pipeline intact and add a parallel REAP-lite chain. The new chain reuses manifest/config/rewrite plumbing, swaps in a new selection module, and writes a richer report plus explicit future-calibration argument rejection.

**Tech Stack:** Python 3, PyTorch, safetensors, pytest

---

### Task 1: Add REAP-lite selection tests

**Files:**
- Create: `tests/test_selection_reap_lite.py`
- Reference: `deepseekv32_prune/selection.py`
- Reference: `tests/test_selection.py`

- [ ] **Step 1: Write failing tests for router score, expert score, combined score, and grouped selection**

```python
from __future__ import annotations

import torch

from deepseekv32_prune.selection_reap_lite import (
    combine_scores,
    compute_expert_weight_scores,
    compute_router_scores,
    selection_from_reap_lite_scores,
)


def test_compute_router_scores_l2_returns_row_norms() -> None:
    gate = torch.tensor([[3.0, 4.0], [5.0, 12.0]], dtype=torch.float32)
    scores = compute_router_scores(gate, metric="l2")
    assert torch.allclose(scores, torch.tensor([5.0, 13.0]))


def test_compute_expert_weight_scores_mean_l2_averages_proj_norms() -> None:
    expert_tensors = {
        0: {
            "gate_proj.weight": torch.tensor([[3.0, 4.0]], dtype=torch.float32),
            "up_proj.weight": torch.tensor([[6.0, 8.0]], dtype=torch.float32),
            "down_proj.weight": torch.tensor([[5.0, 12.0]], dtype=torch.float32),
        }
    }
    scores = compute_expert_weight_scores(expert_tensors, metric="mean_l2")
    assert torch.allclose(scores, torch.tensor([10.0]))


def test_combine_scores_mul_normalizes_each_side_before_product() -> None:
    combined = combine_scores(
        router_scores=torch.tensor([2.0, 4.0], dtype=torch.float32),
        expert_scores=torch.tensor([3.0, 6.0], dtype=torch.float32),
        combine="mul",
        eps=1e-12,
    )
    assert torch.allclose(combined, torch.tensor([0.25, 1.0]))


def test_selection_from_reap_lite_scores_keeps_top_per_group() -> None:
    selection = selection_from_reap_lite_scores(
        layer_idx=1,
        combined_scores=torch.tensor([0.9, 0.2, 0.8, 0.1], dtype=torch.float32),
        num_groups=2,
        experts_per_group_to_keep=1,
    )
    assert selection.kept_expert_ids == [0, 2]
```

- [ ] **Step 2: Run the new test file and verify it fails**

Run: `cd /root/wangxuan/deepseekv3.2-prune && python3 -m pytest tests/test_selection_reap_lite.py -q`
Expected: FAIL with `ModuleNotFoundError` or missing symbol errors for `selection_reap_lite`

- [ ] **Step 3: Implement the minimal REAP-lite scoring module**

```python
from __future__ import annotations

import torch

from .manifest import LayerSelection, build_layer_selection
from .selection import build_group_ranges


SUPPORTED_ROUTER_METRICS = {"l2"}
SUPPORTED_EXPERT_METRICS = {"mean_l2"}
SUPPORTED_COMBINE = {"mul"}
EXPERT_WEIGHT_SUFFIXES = (
    "gate_proj.weight",
    "up_proj.weight",
    "down_proj.weight",
)


def compute_router_scores(gate_weight: torch.Tensor, metric: str = "l2") -> torch.Tensor:
    if metric != "l2":
        raise ValueError(f"unsupported router score metric: {metric}")
    return gate_weight.to(torch.float32).norm(dim=1)


def compute_expert_weight_scores(
    expert_tensors: dict[int, dict[str, torch.Tensor]],
    metric: str = "mean_l2",
) -> torch.Tensor:
    if metric != "mean_l2":
        raise ValueError(f"unsupported expert score metric: {metric}")
    scores = []
    for expert_id in sorted(expert_tensors):
        norms = [
            expert_tensors[expert_id][suffix].to(torch.float32).norm()
            for suffix in EXPERT_WEIGHT_SUFFIXES
        ]
        scores.append(torch.stack(norms).mean())
    return torch.stack(scores)


def combine_scores(
    router_scores: torch.Tensor,
    expert_scores: torch.Tensor,
    combine: str = "mul",
    eps: float = 1e-12,
) -> torch.Tensor:
    if combine != "mul":
        raise ValueError(f"unsupported score combine mode: {combine}")
    router_norm = router_scores / torch.clamp(router_scores.max(), min=eps)
    expert_norm = expert_scores / torch.clamp(expert_scores.max(), min=eps)
    return router_norm * expert_norm


def selection_from_reap_lite_scores(
    layer_idx: int,
    combined_scores: torch.Tensor,
    num_groups: int,
    experts_per_group_to_keep: int,
) -> LayerSelection:
    kept = []
    for group_range in build_group_ranges(combined_scores.shape[0], num_groups):
        group_ids = list(group_range)
        ranked = sorted(group_ids, key=lambda idx: float(combined_scores[idx]), reverse=True)
        kept.extend(ranked[:experts_per_group_to_keep])
    return build_layer_selection(layer_idx=layer_idx, kept_expert_ids=kept)
```

- [ ] **Step 4: Re-run the new selection tests**

Run: `cd /root/wangxuan/deepseekv3.2-prune && python3 -m pytest tests/test_selection_reap_lite.py -q`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tests/test_selection_reap_lite.py deepseekv32_prune/selection_reap_lite.py
git commit -m "feat: add reap-lite selection scoring"
```

### Task 2: Add REAP-lite CLI tests and implement the new entrypoint

**Files:**
- Create: `tests/test_cli_reap_lite.py`
- Create: `deepseekv32_prune/cli_reap_lite.py`
- Create: `scripts/prune_deepseek_v32_reap_lite.py`
- Modify: `tests/conftest.py`
- Reference: `deepseekv32_prune/cli.py`

- [ ] **Step 1: Write failing CLI tests for the new script path**

```python
from __future__ import annotations

import json

import pytest

from conftest import build_toy_model_dir
from deepseekv32_prune.cli_reap_lite import main


def test_reap_lite_main_prunes_toy_model_and_writes_metadata(tmp_path) -> None:
    source_dir = build_toy_model_dir(tmp_path)
    output_dir = tmp_path / "pruned-reap-lite"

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
    report_text = (output_dir / "prune_report.md").read_text(encoding="utf-8")
    assert "selection_method: `reap_lite`" in report_text
    assert "router_score_metric: `l2`" in report_text
    config = json.loads((output_dir / "config.json").read_text(encoding="utf-8"))
    assert config["n_routed_experts"] == 2


@pytest.mark.parametrize(
    "extra_args",
    [
        ["--calibration-data", "/tmp/prompts.jsonl"],
        ["--calibration-format", "jsonl"],
        ["--activation-score-source", "hooks"],
    ],
)
def test_reap_lite_main_rejects_future_calibration_args(tmp_path, extra_args) -> None:
    source_dir = build_toy_model_dir(tmp_path)
    output_dir = tmp_path / "pruned-reap-lite"

    with pytest.raises(ValueError, match="activation-aware calibration"):
        main(
            [
                "--input-model-dir",
                str(source_dir),
                "--output-dir",
                str(output_dir),
                "--target-routed-experts",
                "2",
                "--experts-per-group-to-keep",
                "1",
                *extra_args,
            ]
        )
```

- [ ] **Step 2: Run the new CLI tests and verify they fail**

Run: `cd /root/wangxuan/deepseekv3.2-prune && python3 -m pytest tests/test_cli_reap_lite.py -q`
Expected: FAIL with `ModuleNotFoundError` for `cli_reap_lite`

- [ ] **Step 3: Extend the toy checkpoint fixture and implement the new CLI/script**

```python
tensors.update(
    {
        "model.layers.1.mlp.experts.0.up_proj.weight": torch.full((2, 2), 4.0),
        "model.layers.1.mlp.experts.0.down_proj.weight": torch.full((2, 2), 2.0),
        "model.layers.1.mlp.experts.1.up_proj.weight": torch.full((2, 2), 1.0),
        "model.layers.1.mlp.experts.1.down_proj.weight": torch.full((2, 2), 1.0),
        "model.layers.1.mlp.experts.2.up_proj.weight": torch.full((2, 2), 5.0),
        "model.layers.1.mlp.experts.2.down_proj.weight": torch.full((2, 2), 5.0),
        "model.layers.1.mlp.experts.3.up_proj.weight": torch.full((2, 2), 1.0),
        "model.layers.1.mlp.experts.3.down_proj.weight": torch.full((2, 2), 1.0),
    }
)
```

```python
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
```

```python
#!/usr/bin/env python3
from deepseekv32_prune.cli_reap_lite import main


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 4: Re-run the REAP-lite CLI tests**

Run: `cd /root/wangxuan/deepseekv3.2-prune && python3 -m pytest tests/test_cli_reap_lite.py -q`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tests/conftest.py tests/test_cli_reap_lite.py deepseekv32_prune/cli_reap_lite.py scripts/prune_deepseek_v32_reap_lite.py
git commit -m "feat: add reap-lite pruning cli"
```

### Task 3: Add report coverage, preserve existing behavior, and verify the full suite

**Files:**
- Modify: `deepseekv32_prune/report.py`
- Modify: `tests/test_cli.py`
- Modify: `tests/test_cli_reap_lite.py`
- Reference: `docs/how-to-run-pruner.md`

- [ ] **Step 1: Write a failing assertion that the original report stays unchanged and the REAP-lite report includes extra metadata**

```python
def test_main_prunes_toy_model_and_writes_report(tmp_path) -> None:
    ...
    report_text = (output_dir / "prune_report.md").read_text(encoding="utf-8")
    assert "selection_method:" not in report_text
```

```python
def test_reap_lite_main_prunes_toy_model_and_writes_metadata(tmp_path) -> None:
    ...
    assert "expert_score_metric: `mean_l2`" in report_text
    assert "score_combine: `mul`" in report_text
```

- [ ] **Step 2: Run the focused CLI tests and verify the new assertion fails**

Run: `cd /root/wangxuan/deepseekv3.2-prune && python3 -m pytest tests/test_cli.py tests/test_cli_reap_lite.py -q`
Expected: FAIL because report metadata is not yet emitted

- [ ] **Step 3: Extend report writing in a backward-compatible way and document the new script**

```python
def write_report_markdown(
    path: Path,
    source_dir: Path,
    output_dir: Path,
    manifest: dict[int, LayerSelection],
    target_routed_experts: int,
    metadata: dict[str, str] | None = None,
) -> None:
    lines = [...]
    if metadata:
        lines.extend(["", "## Selection Metadata"])
        for key, value in metadata.items():
            lines.append(f"- {key}: `{value}`")
```

```markdown
## REAP-lite variant

python3 scripts/prune_deepseek_v32_reap_lite.py \
  --input-model-dir /home/models/DeepSeek-V3.2 \
  --output-dir /root/wangxuan/deepseekv3.2-prune/artifacts/deepseek-v32-pruned-32e-reap-lite \
  --target-routed-experts 32 \
  --experts-per-group-to-keep 4
```

- [ ] **Step 4: Run the focused tests, then the full suite**

Run: `cd /root/wangxuan/deepseekv3.2-prune && python3 -m pytest tests/test_cli.py tests/test_cli_reap_lite.py -q`
Expected: PASS

Run: `cd /root/wangxuan/deepseekv3.2-prune && python3 -m pytest tests -q`
Expected: PASS with all tests green

- [ ] **Step 5: Commit**

```bash
git add deepseekv32_prune/report.py tests/test_cli.py tests/test_cli_reap_lite.py docs/how-to-run-pruner.md
git commit -m "docs: document reap-lite pruning workflow"
```
