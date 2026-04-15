from __future__ import annotations

import json

from deepseekv32_prune.calib_data import load_calibration_records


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
