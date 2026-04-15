from __future__ import annotations

from pathlib import Path

from deepseekv32_prune.calib_cli import build_parser
from deepseekv32_prune import calib_cli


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


def test_load_tokenizer_prefers_mistral_regex_fix(monkeypatch) -> None:
    calls = []

    def fake_from_pretrained(model_dir, **kwargs):
        calls.append((model_dir, kwargs))
        return "tokenizer"

    monkeypatch.setattr(calib_cli.AutoTokenizer, "from_pretrained", fake_from_pretrained)

    tokenizer = calib_cli.load_tokenizer(Path("/tmp/model"))

    assert tokenizer == "tokenizer"
    assert calls == [
        (
            Path("/tmp/model"),
            {"trust_remote_code": True, "fix_mistral_regex": True},
        )
    ]


def test_load_tokenizer_falls_back_when_fix_flag_is_unsupported(monkeypatch) -> None:
    calls = []

    def fake_from_pretrained(model_dir, **kwargs):
        calls.append((model_dir, kwargs))
        if "fix_mistral_regex" in kwargs:
            raise TypeError("unexpected keyword argument 'fix_mistral_regex'")
        return "tokenizer"

    monkeypatch.setattr(calib_cli.AutoTokenizer, "from_pretrained", fake_from_pretrained)

    tokenizer = calib_cli.load_tokenizer(Path("/tmp/model"))

    assert tokenizer == "tokenizer"
    assert calls == [
        (
            Path("/tmp/model"),
            {"trust_remote_code": True, "fix_mistral_regex": True},
        ),
        (Path("/tmp/model"), {"trust_remote_code": True}),
    ]
