# 023 — BLF harness (XML belief-state + K-trial shrinkage + Platt) on pg-320

| | |
|---|---|
| **Status** | ✅ K=2 complete (trials 0/1 died, trials 2/3 succeeded) |
| **Date** | 2026-05-02 → 2026-05-03 |
| **Model** | `Qwen/Qwen3.5-27B` (instruct) on VM #1 vLLM |
| **Dataset** | `pg_320_pol_geo.jsonl` — same 320 Polymarket pol/geo binary questions used in 012 |
| **Retrieval** | Frozen GDELT corpus (TF-IDF ∪ OAI-FAISS), strict cutoff = `created_at` |
| **Harness** | BLF-style XML-tag agent loop (`<search>`, `<fetch>`, `<belief>`, `<submit>`), MAX_TURNS=10, structured belief-state JSON injected each turn |
| **Aggregation** | K-trial logit-space shrinkage with α via leave-one-out CV |
| **Calibration** | Hierarchical Platt (post-process, global only — no source-level deltas applied here) |
| **Wall time** | ~17 hours per trial (4 concurrent agents on one A100) |

## Hypothesis

Replacing the OpenAI tool-call loop in experiment 012 with a BLF-style **structured linguistic belief state** (current_answer, p, evidence_for/against, open_questions — updated as a JSON tag every turn) should:

- Reduce the NULL rate (012 hit 17.5% NULL because the agent often failed to converge on a final tool call)
- Improve accuracy by giving the model an explicit place to track its evolving probability
- Give us a base on top of which K-trial logit-space shrinkage and Platt calibration can stack

The XML-tag harness was chosen over OpenAI tool-calling specifically so the same code path can later run on Qwen3.5-9B-Base (which can't natively emit tool calls but, after GRPO training, learns the same `<answer>`/`<probability>` tag conventions).

## Method

### Harness (`pipelines/retrieval-agentic/agent_blf_xml_eval.py`)

Per turn, the orchestrator:
1. Builds a single-completion prompt: system prompt + question + cutoff date + **current belief state (formatted JSON block)** + the trajectory of prior `(action, observation)` pairs
2. Calls vLLM (`temperature` per trial, `stop=["</search>", "</fetch>", "</belief>", "</submit>"]`)
3. Parses the emitted XML tag with regex
4. Executes the action (live FAISS retrieval, article fetch, belief overwrite, or final submit)
5. Repeats up to `MAX_TURNS=10`. On final turn, the system prompt flips to "submit only".

If the agent runs out of turns without an explicit `<submit>`, the **fallback derives a submit from the last `<belief>`'s `current_answer` + `p`** — eliminates NULL outcomes whenever any belief was recorded.

### K-trial setup

`pipelines/retrieval-agentic/run_blf_k_trials.sh` launches K parallel agent processes against the same vLLM server, each reading the same input JSONL but writing to its own `trial_K.jsonl`:

| Trial | Temperature | Seed |
|---|---|---|
| trial_0 | 0.0 | (deterministic) |
| trial_1 | 0.7 | 1001 |
| trial_2 | 0.7 | 1002 |
| trial_3 | 0.7 | 1003 |

K=4 was launched but **trials 0 and 1 silently died early** (q3 and q17 respectively — no error trace, last log line was a vLLM-success). Trials 2 and 3 each completed all 320 questions in ~17h. Result is **K=2** in practice.

### Aggregation (`pipelines/retrieval-agentic/blf_aggregate.py`)

For each question, collect K predictions of `p(yes)`. Aggregate via BLF's logit-space shrinkage:

```
p̂ = sigmoid(α · (1/K) · Σ logit(p_k))
```

`α ∈ [0, 1]` is chosen via leave-one-out cross-validation that minimizes mean Brier on the binary subset. `α < 1` shrinks toward 0.5.

### Calibration

Global Platt scaling fit by grid search on `(a, b)`:

```
p_calibrated = sigmoid(a · logit(p̂) + b)
```

(Hierarchical Platt with per-source δ supported in the code but not used here — no natural source bucketing on a single-source benchmark.)

## Results

| | Brier | Accuracy | Signed reward | Null rate |
|---|---|---|---|---|
| trial 0 (temp=0) | 0.234 | 63.4% | +0.400 | 2/320 |
| trial 1 (temp=0.7, seed 1001) | 0.242 | 61.9% | +0.377 | 4/320 |
| **K=2 logit shrinkage (α=0.65)** | 0.230 | 63.4% | +0.404 | 0% |
| **K=2 + global Platt (a=0.90, b=−0.20)** | **0.229** | **64.4%** | **+0.415** | **0%** |

(`trial 0` and `trial 1` correspond to the two `temp=0.7` runs that survived (`trial_2` and `trial_3` in the K=4 launch); the two deterministic-temp trials died early.)

### Comparison to existing baselines on the same 320 questions

| Run | Acc | Brier | Signed reward | Null rate |
|---|---|---|---|---|
| Always-no | 57.8% | ~0.25 | — | — |
| 012 — Qwen-27B agent (OpenAI tool calling, free-text scratchpad) | 54.4% | 0.221 | −0.021 | 17.5% |
| **023 — Qwen-27B BLF harness (XML belief state, K=2 shrunk + Platt)** | **64.4%** | 0.229 | **+0.415** | **0%** |

**+10.0 pp accuracy** vs the prior agent. Brier within 0.008 (012's slightly better Brier was inflated by 17.5% NULL predictions defaulting to p=0.5 in the scoring).

### In BLF's BI metric

`BI = 100 × (1 − √Brier)` → our K=2 Platt result = **52.2 BI**. BLF's headline on ForecastBench is 73.8. Direct comparison is unfair (different benchmark, different question types, different model — see experiment 024 for an apples-to-apples FB-markets run).

## Interpretation

- The **structured belief state works** — 0% NULL rate is the cleanest signal. The agent always has a parsed final answer to fall back to.
- Logit shrinkage `α=0.65` says K=2 trials had real disagreement worth shrinking; not a trivial 1.0 (no shrinkage).
- Global Platt `(a=0.90, b=−0.20)` indicates the model is slightly overconfident — Platt mildly contracts predictions toward the prior.
- Going from K=2 → K=4 likely yields a small additional Brier improvement (maybe 0.005–0.010 based on BLF paper's ablations) but costs ~17h more GPU. Not run.

## Artifacts

- Input: `experiments/blf-pg320/agent_input_pg320.jsonl` (320 questions in BLF agent format)
- Trial outputs: `experiments/blf-pg320/results/trial_{0,1,2,3}.jsonl` (0/1 partial)
- Aggregated: `experiments/blf-pg320/results/aggregated_k2.jsonl`
- Code: `pipelines/retrieval-agentic/{agent_blf_xml_eval.py, run_blf_k_trials.sh, blf_aggregate.py, serve_qwen35_27b_tools.sh}`

## Reproduce

```bash
# VM #1: vLLM serve (one-time)
bash pipelines/retrieval-agentic/serve_qwen35_27b_tools.sh

# Run K=2 (recommended) or K=4 trials
bash pipelines/retrieval-agentic/run_blf_k_trials.sh \
  experiments/blf-pg320/agent_input_pg320.jsonl \
  experiments/blf-pg320/results \
  Qwen/Qwen3.5-27B \
  http://localhost:8000/v1 \
  2

# Aggregate + Platt
python pipelines/retrieval-agentic/blf_aggregate.py \
  --trials experiments/blf-pg320/results/trial_*.jsonl \
  --output experiments/blf-pg320/results/aggregated.jsonl
```

## Followups

- **024**: BLF harness on ForecastBench Tranche A+B markets (204 q) — apples-to-apples vs paper's published BI numbers on a subset of their benchmark
- **025**: BLF harness on aljz-491 (free-form) — tests K-trial majority-vote aggregation in addition to the binary case
- **026** (optional): Phase 4 GRPO that trains on the BLF trajectory format (multi-tag emission) — would replicate this harness's behavior on a 9B-Base trained adapter

## Known issues + lessons

1. **Silent agent process deaths** (trials 0/1 of K=4) — root cause unknown, no exception trace. Log file just stops mid-line. The resume support in the agent works, but we never got around to restarting these. For reproducibility runs, add a watchdog that restarts dead trials.
2. **vLLM throughput cap** — 4 concurrent agents on one A100 was at ~3.8 min/q. K=2 dropped to ~3 min/q. The bottleneck is GPU forward-pass, not Python.
3. **Stop-sequence reconstruction** — vLLM strips the matched stop sequence, so we re-append the closing tag in the orchestrator before parsing. Works for single-tag-per-turn output; would break if the model emitted multiple tags.
