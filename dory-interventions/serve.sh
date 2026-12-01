#!/usr/bin/env bash
set -euo pipefail

case "${1:-}" in
    l1-kv2) mode=w2r1 ;;
    l2-kv1) mode=w1r2 ;;
    *) echo "Usage: $0 {l1-kv2|l2-kv1}" >&2; exit 2 ;;
esac

export VLLM_PLUGINS=loopbehind_selfcache DORY_SELFCACHE_MODE="$mode"
export VLLM_USE_V2_MODEL_RUNNER=0 VLLM_USE_FLASHINFER_SAMPLER=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

exec python -m vllm.entrypoints.openai.api_server \
    --model "${MODEL:-nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16}" \
    --served-model-name "dory-$1" --host 127.0.0.1 --port "${PORT:-8000}" \
    --dtype bfloat16 --attention-backend FLASH_ATTN \
    --max-model-len 98304 --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.97}" \
    --max-num-seqs 160 --max-num-batched-tokens 8192 --enable-chunked-prefill \
    --no-enable-prefix-caching --generation-config vllm \
    --logits-processors loopbehind_dory.force_prompt:ForceLastPromptToken \
    --hf-overrides '{"n_recurrent_loops":2,"recurrent_kv_cache_mode":"per_loop"}' \
    --enforce-eager --no-async-scheduling --seed 20261102
