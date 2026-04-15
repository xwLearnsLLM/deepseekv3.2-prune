from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class CalibrationRecord:
    kind: str
    prompt: str | None = None
    messages: list[dict] | None = None


def load_calibration_records(
    path: Path,
    max_samples: int | None = None,
) -> list[CalibrationRecord]:
    if not path.exists():
        raise FileNotFoundError(f"calibration data does not exist: {path}")

    records: list[CalibrationRecord] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            payload = json.loads(line)
            if "prompt" in payload:
                records.append(CalibrationRecord(kind="prompt", prompt=payload["prompt"]))
            elif "messages" in payload:
                records.append(CalibrationRecord(kind="messages", messages=payload["messages"]))
            elif "input" in payload:
                records.append(CalibrationRecord(kind="prompt", prompt=payload["input"]))
            else:
                raise ValueError(
                    f"line {line_number} must contain prompt, messages, or input"
                )

            if max_samples is not None and len(records) >= max_samples:
                break

    if not records:
        raise ValueError(f"no calibration samples found in {path}")
    return records
