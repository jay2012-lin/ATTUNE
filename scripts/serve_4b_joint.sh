#!/bin/bash
cd "${ATTUNE_ROOT:-.}"
export VLLM_ALLOW_RUNTIME_LORA_UPDATING=True VLLM_HOST=127.0.0.1
exec ${VLLM:-vllm} serve ${MODEL_DIR:-models}/Qwen3.5-4B --served-model-name qwen3.5-4b \
  --port ${PORT:-8010} --host 127.0.0.1 --max-model-len 65536 --gpu-memory-utilization ${GPU_UTIL:-0.8} \
  --limit-mm-per-prompt '{"image": 8}' --reasoning-parser qwen3 --default-chat-template-kwargs '{"enable_thinking": false}' \
  --enable-lora --max-lora-rank 64 --max-loras 8 --max-num-seqs 256
