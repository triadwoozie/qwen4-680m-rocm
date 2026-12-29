#!/usr/bin/env bash
set -euo pipefail

# Qwen4-35B-A3B UD-IQ2_XXS launcher (ROCm/HIP gfx1030 on Radeon 680M)
# Usage: ./run-qwen4.sh [64k|lowram|32k|128k-q4|8k]
# Optional env: LLAMA_PP=1.5 (overrides --presence-penalty, default 0.0)
# Note: keep LLAMA_MOE_CACHE_IN_GRAPH=0 and GGML_CUDA_ENABLE_UNIFIED_MEMORY unset.
# Wait for NVMe hwmon3 temp1 < 55 C and temp2 < 60 C between heavy benchmark runs.

MODE="${1:-64k}"
LLAMA_PP="${LLAMA_PP:-0.0}"
BATCH_ARGS=(-b 2048 -ub 2048)
MODEL="/models/qwen4/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
BIN="/home/triadwoozie/Documents/LLM/llama.cpp/build-rocm/bin/llama-server"

case "$MODE" in
  8k)
    CTX_ARGS=(-c 8192)
    ;;
  32k)
    CTX_ARGS=(-c 32768)
    ;;
  64k)
    CTX_ARGS=(-c 65536 -ctk q8_0 -ctv q8_0)
    ;;
  lowram)
    CTX_ARGS=(-c 65536 -ctk q8_0 -ctv q8_0)
    BATCH_ARGS=(-b 1024 -ub 1024)
    ;;
  128k-q4)
    CTX_ARGS=(-c 131072 -ctk q4_0 -ctv q4_0)
    ;;
  *)
    echo "Usage: $0 [64k|lowram|32k|128k-q4|8k]" >&2
    exit 1
    ;;
esac

echo "Starting Qwen4-35B-A3B UD-IQ2_XXS (mode=$MODE, cache=3584 MiB, batch=${BATCH_ARGS[*]}, MTP n-max=2, vocab=65536, temp=0.6, pp=$LLAMA_PP)"
echo "WARNING: keep LLAMA_MOE_CACHE_IN_GRAPH=0 and GGML_CUDA_ENABLE_UNIFIED_MEMORY unset."

exec env -u GGML_CUDA_ENABLE_UNIFIED_MEMORY \
  HSA_OVERRIDE_GFX_VERSION=10.3.0 \
  GPU_ENABLE_WGP_MODE=0 \
  LLAMA_MOE_CACHE_DIRECT_IO=1 \
  LLAMA_MOE_CACHE_WARMUP=0 \
  LLAMA_MOE_CACHE_IN_GRAPH=0 \
  LLAMA_MOE_CACHE_IO_URING=1 \
  LLAMA_MOE_CACHE_PACK=/home/triadwoozie/models/qwen4_experts \
  LLAMA_MTP_DRAFT_VOCAB=65536 \
  "$BIN" \
    -m "$MODEL" \
    -ngl 99 \
    -ot 'blk\.40\.ffn_.*_exps=ROCm0' \
    -cmoe --no-repack --load-mode mmap \
    --lazy-mode on -ot per_layer_token_embd=CPU \
    --moe-cache-mib 3584 --moe-cache-cpu-share 0 \
    --parallel 1 "${CTX_ARGS[@]}" "${BATCH_ARGS[@]}" --cache-ram 1024 \
    --slot-save-path /models/qwen4/slots \
    -fa on --fit off \
    --spec-type draft-mtp --spec-draft-n-max 2 \
    --host 127.0.0.1 --port 8080 \
    --jinja --alias qwen4-35b-a3b --temp 0.6 --top-p 0.95 --top-k 20 \
    --min-p 0.01 --presence-penalty "$LLAMA_PP"
