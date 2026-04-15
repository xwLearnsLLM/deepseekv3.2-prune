# How To Run The DeepSeek-V3.2 Pruner

## Prune Command

Run this from `/root/wangxuan/deepseekv3.2-prune`:

```bash
python3 scripts/prune_deepseek_v32.py \
  --input-model-dir /home/models/DeepSeek-V3.2 \
  --output-dir /root/wangxuan/deepseekv3.2-prune/artifacts/deepseek-v32-pruned-16e \
  --target-routed-experts 16 \
  --experts-per-group-to-keep 2
```

## REAP-lite Prune Command

This keeps the original gate-norm script untouched and uses the stronger static proxy scorer:

```bash
python3 scripts/prune_deepseek_v32_reap_lite.py \
  --input-model-dir /home/models/DeepSeek-V3.2 \
  --output-dir /root/wangxuan/deepseekv3.2-prune/artifacts/deepseek-v32-pruned-32e-reap-lite \
  --target-routed-experts 32 \
  --experts-per-group-to-keep 4
```

## Forward-Only Calibration Command

This runs a single-GPU, prefill-only calibration pass over `DeepSeek-V3.2-REAP-345B-A37B` and writes saliency plus a pruning manifest:

```bash
python3 scripts/calibrate_deepseek_v3_reap345b.py \
  --model-dir /home/models/DeepSeek-V3.2-REAP-345B-A37B \
  --data-jsonl /path/to/calib.jsonl \
  --output-dir /root/wangxuan/deepseekv3.2-prune/models/reap345b-calib \
  --target-routed-experts 64 \
  --experts-per-group-to-keep 8 \
  --max-samples 128 \
  --batch-size 4 \
  --max-seq-len 1024 \
  --device cuda:1 \
  --dtype bfloat16
```

## Expected Outputs

- `config.json`
- `configuration.json`
- `model.safetensors.index.json`
- safetensors shards
- `tokenizer.json`
- `tokenizer_config.json`
- `generation_config.json`
- `encoding/`
- `prune_manifest.json`
- `prune_report.md`

## vLLM Offline Validation Command

You said you will run vLLM yourself. A first validation command to try is:

```bash
CUDA_VISIBLE_DEVICES=0,1 python3 -m vllm.entrypoints.openai.api_server \
  --model /root/wangxuan/deepseekv3.2-prune/artifacts/deepseek-v32-pruned-16e \
  --served-model-name deepseek-v32-pruned-16e \
  --tokenizer-mode deepseek_v32 \
  --tensor-parallel-size 2 \
  --max-model-len 4096
```

Use short prompts first. The first acceptance bar is: the model loads on 2 H20 cards, generates non-empty readable text, and does not hit shape, kernel, or NaN errors.

For the REAP-lite variant, point `--model` at the REAP-lite output directory and keep the rest of the vLLM command the same.
