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
    metadata: dict[str, str] | None = None,
    layer_details: dict[int, list[str]] | None = None,
) -> None:
    lines = [
        "# DeepSeek-V3.2 Prune Report",
        "",
        f"- Source: `{source_dir}`",
        f"- Output: `{output_dir}`",
        f"- Target routed experts: `{target_routed_experts}`",
    ]
    if metadata:
        lines.extend(["", "## Selection Metadata"])
        for key, value in metadata.items():
            lines.append(f"- {key}: `{value}`")
    lines.extend(["", "## Layer Selections"])
    for layer_idx, selection in sorted(manifest.items()):
        lines.append(f"- Layer {layer_idx}: {selection.kept_expert_ids}")
        for detail in (layer_details or {}).get(layer_idx, []):
            lines.append(f"  - {detail}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
