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
    assert "expert_score_metric: `mean_l2`" in report_text
    assert "score_combine: `mul`" in report_text
    assert "Group 0: 1 (0.800000)" in report_text
    assert "Group 1: 3 (0.560000)" in report_text

    manifest = json.loads((output_dir / "prune_manifest.json").read_text(encoding="utf-8"))
    assert manifest["1"]["kept_expert_ids"] == [1, 3]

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
