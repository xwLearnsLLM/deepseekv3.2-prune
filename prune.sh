export PYTHONPATH=/root/wangxuan/deepseekv3.2-prune

python3 - <<'PY'
import json
from pathlib import Path

from deepseekv32_prune.config_ops import rewrite_config_for_pruning, validate_layer_selections
from deepseekv32_prune.manifest import build_layer_selection
from deepseekv32_prune.report import write_manifest_json, write_report_markdown
from deepseekv32_prune.rewrite import rewrite_model_directory

N_EXPS = 16
source_dir = Path("/home/models/DeepSeek-V3.2-REAP-345B-A37B")
calib_dir  = Path("/root/wangxuan/deepseekv3.2-prune/models/reap345b-calib-16e")
output_dir = Path("/root/wangxuan/deepseekv3.2-prune/models/reap345b-pruned-16e")

config = json.loads((source_dir / "config.json").read_text(encoding="utf-8"))
payload = json.loads((calib_dir / "prune_manifest.json").read_text(encoding="utf-8"))

manifest = {
    int(layer_idx): build_layer_selection(
        layer_idx=int(layer_idx),
        kept_expert_ids=layer_payload["kept_expert_ids"],
    )
    for layer_idx, layer_payload in payload.items()
}

validate_layer_selections(manifest, target_routed_experts=N_EXPS)
rewrite_model_directory(source_dir=source_dir, output_dir=output_dir, manifest=manifest)

pruned_config = rewrite_config_for_pruning(config, target_routed_experts=N_EXPS)
(output_dir / "config.json").write_text(
    json.dumps(pruned_config, indent=2, sort_keys=True),
    encoding="utf-8",
)

write_manifest_json(output_dir / "prune_manifest.json", manifest)
write_report_markdown(
    output_dir / "prune_report.md",
    source_dir=source_dir,
    output_dir=output_dir,
    manifest=manifest,
    target_routed_experts=N_EXPS,
    metadata={"selection_method": "forward_only_calibration"},
)
PY
