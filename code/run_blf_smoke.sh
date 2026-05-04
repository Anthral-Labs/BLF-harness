#!/usr/bin/env bash
# Run BLF agent harness smoke against the vLLM serving Qwen3.5-9B-Base on VM1.
# 5 stratified binary questions, expected ~5-15 min total wall-clock.
set -euo pipefail
set -x

source ~/.skyrl_env 2>/dev/null || true
set -a; source /data/.env 2>/dev/null; set +a   # OPENAI_API_KEY for OAI embeds
export PATH=/home/ubuntu/.local/bin:$PATH

cd ~/vllm-work
mkdir -p logs

uv run --no-project \
  --with 'openai' \
  --with 'faiss-cpu' \
  --with 'numpy<2' \
  --with 'scipy' \
  --with 'scikit-learn' \
  python /home/ubuntu/vllm-work/agent_blf_eval.py \
    --questions /home/ubuntu/vllm-work/blf_smoke_5.jsonl \
    --output /home/ubuntu/vllm-work/blf_smoke_5_out.jsonl \
    --vllm-base-url http://localhost:8000/v1 \
    --model Qwen/Qwen3.5-9B-Base \
    2>&1 | tee logs/blf_smoke.log
