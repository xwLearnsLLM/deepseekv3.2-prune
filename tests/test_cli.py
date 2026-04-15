from __future__ import annotations

import json

from conftest import build_toy_model_dir
from deepseekv32_prune.cli import main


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

    report_text = (output_dir / "prune_report.md").read_text(encoding="utf-8")
    assert "selection_method:" not in report_text
