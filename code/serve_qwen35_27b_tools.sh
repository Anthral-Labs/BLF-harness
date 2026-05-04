#!/usr/bin/env bash
# Serve Qwen3.5-27B (instruct, cached on VM1) with OpenAI-compatible tool calling.
# Used for the BLF agent harness smoke after Qwen3.5-9B-Base failed at tool calling.
set -euo pipefail
set -x

source ~/.skyrl_env 2>/dev/null || true
export PATH=/home/ubuntu/.local/bin:$PATH
export HF_HOME=/mnt/data2/hf_cache

mkdir -p ~/vllm-work/logs
cd ~/vllm-work

uv run --no-project \
  --with 'torch==2.11.0' \
  --with 'vllm==0.20.0' \
  --with 'transformers>=5.0.0' \
  --with 'accelerate>=1.11.0' \
  python -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen3.5-27B \
    --served-model-name Qwen/Qwen3.5-27B \
    --dtype bfloat16 \
    --gpu-memory-utilization 0.90 \
    --max-model-len 32768 \
    --max-num-batched-tokens 8192 \
    --host 0.0.0.0 \
    --port 8000 \
    --enable-auto-tool-choice \
    --tool-call-parser qwen3_coder \
    --reasoning-parser qwen3 \
    --trust-remote-code
