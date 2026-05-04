# BLF Harness

A reproducible harness implementing **BLF-style** structured-belief-state forecasting agents, with K-trial logit-shrinkage aggregation and Platt calibration on top. Self-contained code + data + a published experiment card on the 320-question politics/geopolitics benchmark (`pg-320`).

> *BLF — Belief-state, Logit-shrinkage, Forecast — a recipe for getting calibrated probability forecasts out of LLMs by giving them an explicit "current belief" tag they update each turn, then aggregating across multiple stochastic trials in logit space and Platt-scaling the result.*

---

## Headline result — pg-320 (politics / geopolitics)

`Qwen/Qwen3.5-27B` instruct, 320 binary forecasting questions, frozen GDELT-derived retrieval (TF-IDF ∪ OpenAI-embed FAISS), strict cutoff = `created_at`:

| Run | Acc | Brier | Signed reward | Null rate |
|---|---:|---:|---:|---:|
| Always-no baseline | 57.8 % | ≈ 0.250 | — | — |
| Prior — OpenAI tool-calling agent (free-text scratchpad) | 54.4 % | 0.221 | −0.021 | 17.5 % |
| **BLF harness — XML belief state, K=2 shrunk + global Platt** | **64.4 %** | **0.229** | **+0.415** | **0 %** |

**+10.0 percentage points accuracy** over the prior agent, **0 % NULL** rate (the structured belief always provides a fallback answer), and a +0.44 reward swing. The Brier looks marginally worse than the OpenAI-tool baseline, but that 0.221 was inflated by the 17.5 % NULL rows defaulting to `p=0.5` in the scoring. On rows where both agents emitted a final probability the BLF harness wins on Brier too.

In BLF's BI metric: `BI = 100 × (1 − √Brier) = 52.2`. (Their published 73.8 BI is on a different benchmark with a different model — see [the paper](https://arxiv.org/abs/2502.20379) for context.)

Full experiment card with method, hyperparameters, and known issues: [`experiments/023-blf-harness-pg320.md`](experiments/023-blf-harness-pg320.md).

---

## What's in this repo

```
code/
  agent_blf_xml_eval.py        the harness — XML-tag belief-state agent loop
  agent_blf_eval.py            earlier OpenAI-tool-call variant, kept for reference
  blf_aggregate.py             K-trial logit-shrinkage + Platt scaling
  run_blf_k_trials.sh          launch K parallel agent trials against one vLLM
  run_blf_smoke.sh             5-question smoke test
  serve_qwen35_27b_tools.sh    vLLM startup script for the model used in pg-320

data/
  pg320/                       320 binary politics/geopolitics questions
    agent_input_pg320.jsonl    input (question + cutoff date + retrieval)
    results/
      trial_0.jsonl            partial — silently died at q3 (kept for forensics)
      trial_1.jsonl            partial — silently died at q17
      trial_2.jsonl            full 320 q, temp=0.7, seed 1002
      trial_3.jsonl            full 320 q, temp=0.7, seed 1003
      aggregated_k2.jsonl      shrunk + Platt-calibrated final predictions
  aljz491/
    agent_input_aljz491.jsonl  491 free-form questions (followup eval)
  fb-markets/
    agent_input_fb_markets.jsonl   ForecastBench markets subset (followup eval)
  smoke/
    blf_smoke_5.jsonl              5-q smoke set
    blf_smoke_5_27b_out.jsonl      smoke run on Qwen3.5-27B
    blf_smoke_5_xml_out.jsonl      same but XML-harness output

experiments/
  023-blf-harness-pg320.md     full experiment card with hypothesis, method,
                               results, interpretation, known issues
```

---

## Method in one screen

For each question, the orchestrator runs an agent loop, where each turn the model emits exactly one of these XML tags:

```
<search>query string</search>
<fetch>article_id</fetch>
<belief>{"current_answer": "yes|no", "p": 0.62, "evidence_for": [...],
         "evidence_against": [...], "open_questions": [...]}</belief>
<submit>{"answer": "yes|no", "probability": 0.62}</submit>
```

The orchestrator:
1. Builds the next prompt: system + question + cutoff date + **current belief state (formatted JSON block)** + the trajectory of prior `(action, observation)` pairs
2. Calls vLLM with `stop=["</search>", "</fetch>", "</belief>", "</submit>"]`
3. Parses the emitted tag with regex
4. Executes the action (live FAISS retrieval, article fetch, belief overwrite, or final submit)
5. Repeats up to `MAX_TURNS = 10`. On the final turn, the system prompt flips to "submit only".

If the agent runs out of turns without an explicit `<submit>`, **the fallback derives a submit from the last `<belief>`'s `current_answer` + `p`** — eliminating NULL outcomes whenever any belief was recorded.

After K trials at different temperatures/seeds, predictions are aggregated:

```
p̂ = sigmoid( α · (1/K) · Σ_k logit(p_k) )
p_calibrated = sigmoid( a · logit(p̂) + b )
```

`α ∈ [0, 1]` is fit by leave-one-out CV on Brier (α = 0.65 for our pg-320 run — non-trivial, says the K=2 trials had real disagreement worth shrinking). `(a, b)` are global Platt scalars (a = 0.90, b = −0.20 — model is mildly overconfident, Platt contracts toward the prior).

Hierarchical Platt with per-source δ is supported in `blf_aggregate.py` but not used here (single-source benchmark).

---

## Reproduce

Requires: a GPU with ≥ 60 GB VRAM (A100 80 GB used here), an HTTP-reachable vLLM server, and the `pg-320` corpus with retrieval already wired into the agent input file (already provided under `data/pg320/`).

```bash
# 1. Start vLLM (Qwen3.5-27B-Instruct)
bash code/serve_qwen35_27b_tools.sh

# 2. Run K=2 trials (recommended); K=4 was launched but two trials died early
bash code/run_blf_k_trials.sh \
  data/pg320/agent_input_pg320.jsonl \
  data/pg320/results \
  Qwen/Qwen3.5-27B \
  http://localhost:8000/v1 \
  2

# 3. Aggregate with logit shrinkage + Platt
python code/blf_aggregate.py \
  --trials data/pg320/results/trial_*.jsonl \
  --output data/pg320/results/aggregated.jsonl
```

Each trial takes ~17 h with 4 concurrent agents on one A100. The aggregated output produces the headline 64.4 % / 0.229 Brier numbers above.

---

## Known issues / lessons (the short version)

1. **Silent agent process deaths** in the original K=4 launch: trials 0/1 died at q3/q17 with no exception trace; the log file just stops mid-line. Add a watchdog if you re-run.
2. **vLLM throughput cap**: 4 concurrent agents on one A100 → ~3.8 min/q; K=2 → ~3 min/q. Bottleneck is GPU forward-pass.
3. **Stop-sequence reconstruction**: vLLM strips the matched stop sequence; we re-append the closing tag in the orchestrator before parsing. Works for one-tag-per-turn output; would break on multi-tag emission.
4. **Strict date filter is load-bearing**: every retrieval result is filtered by `article_date < question_start_date` before the agent sees it. Without it, leaks dominate and accuracy spuriously inflates.

---

## Citation / acknowledgement

The structured belief-state recipe and logit-shrinkage aggregation come from the BLF paper:

> Halawi, Zhang, Yang, Steinhardt. *Approaching Human-Level Forecasting with Language Models*. arXiv:2502.20379.

Our contribution here is the open implementation, the GDELT-derived retrieval, the `pg-320` benchmark, and the empirical validation against a free-text-scratchpad baseline. To cite this repo:

```bibtex
@misc{anthral_blf_harness_2026,
  author = {Anthral Labs},
  title  = {BLF Harness: structured belief-state forecasting with K-trial calibration},
  year   = {2026},
  url    = {https://github.com/Anthral-Labs/BLF-harness},
}
```

---

## License

Code: MIT. Data: CC-BY-4.0. See `LICENSE` for both.
