#!/usr/bin/env bash
# Surgical merge + mixed-precision quantization pipeline for piolpro/cascade-cyber.
#
# Key fixes over the published cascade-cyber-v3-q4_0.gguf & merged-hf/:
#   1. merged-hf/ on HF currently holds v1 (adapter-final), NOT v3. Merge your
#      chosen adapter explicitly onto synthetic0x/Nemotron-Labs-Cascade-3-30B-A3B-Heretic.
#   2. All 116 LoRA-modified tensors (Mamba in/out, Attention q/k/v/o, shared_experts)
#      plus token_embd/output total only ~1.84B params (~5.8% of the model), yet
#      cascade-cyber-v3-q4_0.gguf crushed them to Q4_0 (~8.7%-9.5% weight error vs
#      ~0.5%-1.5% v3 LoRA delta norm). Keeping them at Q8_0 boosts delta SNR ~16x!
#   3. Routed experts (29.37B params, 93.0% of the model, untouched by LoRA) use
#      IQ4_XS (same ~17.97 GB total as v3-q4_0!) or IQ3_M (~14.99 GB, -3.0 GB smaller,
#      fits T4 16GB with KV cache) or IQ3_XXS (~13.61 GB, -4.4 GB smaller).
#
# Usage:
#   BASE_MODEL=/path/to/heretic-hf \
#   ADAPTER=/path/to/adapter-v3-swa-denoised \
#   LLAMA_CPP=/path/to/llama.cpp \
#   CALIB_TXT=/path/to/cyber_calib.txt \
#   EXPERT_QUANT=IQ3_M \
#   bash merge_and_quantize.sh

set -euo pipefail

BASE_MODEL="${BASE_MODEL:?Set BASE_MODEL to local heretic-hf directory}"
ADAPTER="${ADAPTER:?Set ADAPTER to adapter-v3-ckpt300, adapter-v3-swa-denoised, or adapter-v4-soup}"
LLAMA_CPP="${LLAMA_CPP:?Set LLAMA_CPP to built llama.cpp repo directory}"
EXPERT_QUANT="${EXPERT_QUANT:-IQ4_XS}"   # IQ4_XS (~18.0GB), IQ3_M (~15.0GB), IQ3_XXS (~13.6GB)
OUT_DIR="${OUT_DIR:-./out-cascade-cyber}"
CALIB_TXT="${CALIB_TXT:-}"               # Recommended for IQ3_M / IQ3_XXS / IQ4_XS

mkdir -p "$OUT_DIR"

echo "=== Step 1: Merge LoRA adapter into base model (BF16) ==="
python3 - "$BASE_MODEL" "$ADAPTER" "$OUT_DIR/merged-bf16" <<'PY'
import sys, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_dir, adapter_dir, out_dir = sys.argv[1:4]
tok = AutoTokenizer.from_pretrained(base_dir)
model = AutoModelForCausalLM.from_pretrained(base_dir, torch_dtype=torch.bfloat16, device_map="cpu")
model = PeftModel.from_pretrained(model, adapter_dir)
model = model.merge_and_unload()
model.save_pretrained(out_dir, safe_serialization=True, max_shard_size="10GB")
tok.save_pretrained(out_dir)
print("Saved merged BF16 model to", out_dir)
PY

echo "=== Step 2: Convert merged BF16 model to F16/BF16 GGUF ==="
python3 "$LLAMA_CPP/convert_hf_to_gguf.py" \
  "$OUT_DIR/merged-bf16" \
  --outtype bf16 \
  --outfile "$OUT_DIR/cascade-cyber-bf16.gguf"

IMATRIX_ARGS=()
if [[ -n "$CALIB_TXT" ]]; then
  echo "=== Step 3: Build importance matrix on cybersecurity + code calibration text ==="
  "$LLAMA_CPP/build/bin/llama-imatrix" \
    -m "$OUT_DIR/cascade-cyber-bf16.gguf" \
    -f "$CALIB_TXT" \
    -ngl 99 --n-cpu-moe 99 \
    -c 512 --chunks 64 \
    -o "$OUT_DIR/imatrix.dat"
  IMATRIX_ARGS=(--imatrix "$OUT_DIR/imatrix.dat")
else
  echo "=== Step 3: Skipping imatrix (set CALIB_TXT for best IQ3_M/IQ4_XS quality) ==="
fi

echo "=== Step 4: Surgical mixed-precision quantize (Q8_0 LoRA+embd/out, ${EXPERT_QUANT} routed experts) ==="
# Note: llama-quantize expects lowercase ggml type names in --tensor-type
"$LLAMA_CPP/build/bin/llama-quantize" \
  "${IMATRIX_ARGS[@]}" \
  --tensor-type 'token_embd\.weight=q8_0' \
  --tensor-type 'output\.weight=q8_0' \
  --tensor-type 'ssm_in\.weight=q8_0' \
  --tensor-type 'ssm_out\.weight=q8_0' \
  --tensor-type 'attn_(q|k|v|output)\.weight=q8_0' \
  --tensor-type 'ffn_(up|down)_shexp\.weight=q8_0' \
  --tensor-type 'ffn_(up|down)_exps\.weight='"$(echo "$EXPERT_QUANT" | tr '[:upper:]' '[:lower:]')" \
  "$OUT_DIR/cascade-cyber-bf16.gguf" \
  "$OUT_DIR/cascade-cyber-q8dense-${EXPERT_QUANT}.gguf" \
  "$EXPERT_QUANT"

ls -lh "$OUT_DIR/cascade-cyber-q8dense-${EXPERT_QUANT}.gguf"
