#!/usr/bin/env bash
# Launch K parallel BLF agent trials against a vLLM server.
# Each trial uses temperature=0.7 with a different seed for trajectory diversity.
# Trials run as concurrent processes; vLLM batches their requests.
#
# Usage:
#   bash run_blf_k_trials.sh <input_jsonl> <output_dir> <model> <vllm_url> [K=4]
set -euo pipefail

INPUT="${1:?missing input jsonl}"
OUT_DIR="${2:?missing output dir}"
MODEL="${3:?missing model}"
VLLM_URL="${4:-http://localhost:8000/v1}"
K="${5:-4}"

mkdir -p "$OUT_DIR/logs"

source ~/.skyrl_env 2>/dev/null || true
set -a; source /data/.env 2>/dev/null || true; set +a
export PATH=/home/ubuntu/.local/bin:$PATH

# Trial 0: temp=0 (deterministic baseline). Trials 1..K-1: temp=0.7 with different seeds.
for k in $(seq 0 $((K-1))); do
    if [ "$k" -eq 0 ]; then
        TEMP=0.0
        SEED_ARG=""
    else
        TEMP=0.7
        SEED_ARG="--seed $((1000 + k))"
    fi
    OUT="$OUT_DIR/trial_${k}.jsonl"
    LOG="$OUT_DIR/logs/trial_${k}.log"
    echo "[$k] temp=$TEMP seed=$SEED_ARG -> $OUT"
    nohup uv run --no-project \
        --with openai --with faiss-cpu --with 'numpy<2' --with scipy --with scikit-learn \
        python /home/ubuntu/vllm-work/agent_blf_xml_eval.py \
            --questions "$INPUT" \
            --output "$OUT" \
            --vllm-base-url "$VLLM_URL" \
            --model "$MODEL" \
            --temperature "$TEMP" \
            $SEED_ARG \
            > "$LOG" 2>&1 &
    echo "  pid=$!"
done

wait
echo "All $K trials done."
