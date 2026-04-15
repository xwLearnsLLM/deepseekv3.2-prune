from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Callable

from .calib_data import CalibrationRecord


def load_encode_messages(model_dir: Path) -> Callable:
    encoding_path = model_dir / "encoding" / "encoding_dsv32.py"
    if not encoding_path.exists():
        raise FileNotFoundError(f"missing official encoding file: {encoding_path}")

    spec = importlib.util.spec_from_file_location(
        "deepseek_v3_official_encoding",
        encoding_path,
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"failed to load encoding module from {encoding_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.encode_messages


def record_to_messages(record: CalibrationRecord) -> list[dict]:
    if record.kind == "messages":
        assert record.messages is not None
        return record.messages
    if record.kind == "prompt":
        assert record.prompt is not None
        return [{"role": "user", "content": record.prompt}]
    raise ValueError(f"unsupported calibration record kind: {record.kind}")


def encode_records(
    records: list[CalibrationRecord],
    tokenizer,
    encode_messages_fn: Callable,
    max_seq_len: int,
) -> list[list[int]]:
    token_batches: list[list[int]] = []
    for index, record in enumerate(records):
        prompt_text = encode_messages_fn(
            record_to_messages(record),
            thinking_mode="chat",
            drop_thinking=True,
            add_default_bos_token=True,
        )
        token_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
        if not token_ids:
            raise ValueError(f"record {index} encoded to empty token ids")
        if len(token_ids) > max_seq_len:
            raise ValueError(
                f"record {index} length {len(token_ids)} exceeds max_seq_len {max_seq_len}"
            )
        token_batches.append(token_ids)
    return token_batches
