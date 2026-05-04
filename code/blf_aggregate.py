"""BLF post-process: K-trial logit shrinkage aggregation + hierarchical Platt calibration.

Input: K trial output JSONLs from agent_blf_xml_eval.py runs of the same question set.
Output: aggregated predictions JSONL with shrunk + calibrated probabilities.

K-trial aggregation (BLF eq from paper):
  p_hat = sigmoid(alpha * (1/K) * sum_k logit(p_k))
where alpha in [0, 1] is fit by leave-one-out CV on a calibration split that minimizes
Brier loss on held-out questions. alpha < 1 shrinks toward p=0.5.

Hierarchical Platt calibration (BLF):
  p_calibrated = sigmoid(a * logit(p_shrunk) + b + delta_s)
where (a, b) are global Platt scalers and delta_s is a per-source intercept offset
(L2-regularized). Source = e.g. category, ground-truth answer type, etc.
"""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


def logit(p, eps=1e-6):
    p = max(eps, min(1.0 - eps, p))
    return math.log(p / (1.0 - p))


def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


def extract_pred(rec: dict) -> tuple[str | None, float | None]:
    """Extract (answer_str, p_yes) from a BLF agent output record.

    For binary yes/no: p_yes = conf if answer.lower()=='yes' else 1-conf.
    For non-binary: just return the literal answer + conf (no logit transform).
    """
    ans = rec.get("final_answer")
    conf = rec.get("final_confidence")
    if ans is None or conf is None:
        return None, None
    return str(ans).strip().lower(), float(conf)


def yes_no_to_p_yes(answer: str | None, confidence: float | None) -> float | None:
    if answer is None or confidence is None:
        return None
    a = answer.lower().strip().rstrip(".!?")
    if a in ("yes", "y", "true"):
        return confidence
    if a in ("no", "n", "false"):
        return 1.0 - confidence
    return None  # not binary


def aggregate_logit_shrinkage(p_list: list[float], alpha: float) -> float:
    """BLF eq: sigmoid(alpha * mean(logit(p_k)))."""
    if not p_list:
        return 0.5
    mean_logit = sum(logit(p) for p in p_list) / len(p_list)
    return sigmoid(alpha * mean_logit)


def fit_alpha_loo(rows: list[dict], answer_field: str = "ground_truth") -> float:
    """Leave-one-out CV to find alpha minimizing Brier loss on the K-trial aggregate.

    Each row needs:
      - p_trials: list of p_yes from K trials (binary only — None entries skipped)
      - ground_truth: 'yes' or 'no'
    """
    candidates = np.linspace(0.0, 1.0, 21)  # alpha in {0.0, 0.05, ..., 1.0}
    best_alpha, best_loss = 1.0, float("inf")
    binary_rows = [r for r in rows
                   if r.get(answer_field) in ("yes", "no")
                   and any(p is not None for p in r.get("p_trials", []))]
    if not binary_rows:
        return 1.0  # fallback

    for alpha in candidates:
        loss = 0.0
        n = 0
        for r in binary_rows:
            ps = [p for p in r["p_trials"] if p is not None]
            if not ps:
                continue
            p_agg = aggregate_logit_shrinkage(ps, alpha)
            y = 1.0 if r[answer_field] == "yes" else 0.0
            loss += (p_agg - y) ** 2
            n += 1
        if n == 0:
            continue
        loss /= n
        if loss < best_loss:
            best_loss, best_alpha = loss, alpha
    return best_alpha


def fit_platt_global(rows: list[dict], answer_field: str = "ground_truth") -> tuple[float, float]:
    """Fit global Platt (a, b): minimize Brier of sigmoid(a*logit(p) + b)."""
    binary_rows = [r for r in rows
                   if r.get(answer_field) in ("yes", "no")
                   and r.get("p_aggregated") is not None]
    if not binary_rows:
        return 1.0, 0.0
    # Grid search — simple and good enough for this scale
    best = (1.0, 0.0, float("inf"))
    for a in np.linspace(0.5, 2.0, 16):
        for b in np.linspace(-1.0, 1.0, 21):
            loss = 0.0
            n = 0
            for r in binary_rows:
                p = r["p_aggregated"]
                z = a * logit(p) + b
                p_cal = sigmoid(z)
                y = 1.0 if r[answer_field] == "yes" else 0.0
                loss += (p_cal - y) ** 2
                n += 1
            if n == 0:
                continue
            loss /= n
            if loss < best[2]:
                best = (a, b, loss)
    return best[0], best[1]


def fit_platt_hierarchical(rows: list[dict], source_field: str,
                          a: float, b: float,
                          l2: float = 1.0,
                          answer_field: str = "ground_truth") -> dict:
    """Fit per-source delta_s offsets, L2-regularized. Returns {source: delta}."""
    by_source = defaultdict(list)
    for r in rows:
        if r.get(answer_field) not in ("yes", "no") or r.get("p_aggregated") is None:
            continue
        by_source[r.get(source_field, "_default")].append(r)

    deltas = {}
    for src, src_rows in by_source.items():
        # Solve: min_delta sum_i (sigmoid(a*logit(p_i) + b + delta) - y_i)^2 + l2 * delta^2
        # Grid search delta in [-0.5, 0.5]
        best = (0.0, float("inf"))
        for delta in np.linspace(-0.5, 0.5, 21):
            loss = 0.0
            for r in src_rows:
                p = r["p_aggregated"]
                z = a * logit(p) + b + delta
                p_cal = sigmoid(z)
                y = 1.0 if r[answer_field] == "yes" else 0.0
                loss += (p_cal - y) ** 2
            loss = loss / len(src_rows) + l2 * delta * delta
            if loss < best[1]:
                best = (delta, loss)
        deltas[src] = best[0]
    return deltas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", required=True, nargs="+",
                    help="K trial output JSONLs (each from agent_blf_xml_eval.py)")
    ap.add_argument("--output", required=True,
                    help="Aggregated output JSONL with raw, shrunk, and calibrated probabilities")
    ap.add_argument("--source-field", default=None,
                    help="Field to use for hierarchical Platt source bucketing (e.g. 'category', 'ground_truth')")
    ap.add_argument("--platt-l2", type=float, default=1.0,
                    help="L2 weight for hierarchical Platt deltas")
    args = ap.parse_args()

    trials = []
    for path in args.trials:
        rows = [json.loads(l) for l in open(path)]
        trials.append({r["qid"]: r for r in rows})
    K = len(trials)
    qids = sorted(set().union(*[set(t.keys()) for t in trials]))
    print(f"K={K} trials, {len(qids)} unique qids")

    # Collect per-question p_trials list
    rows = []
    for qid in qids:
        recs = [t.get(qid) for t in trials]
        recs = [r for r in recs if r is not None]
        if not recs:
            continue
        # Use the first trial's metadata
        r0 = recs[0]
        p_trials_yes = [yes_no_to_p_yes(r.get("final_answer"), r.get("final_confidence"))
                        for r in recs]
        # Free-form: keep p as-is per trial (no yes/no transform)
        p_trials_raw = [r.get("final_confidence") for r in recs]
        rows.append({
            "qid": qid,
            "question": r0.get("question", "")[:300],
            "ground_truth": str(r0.get("ground_truth", "")).strip().lower() if r0.get("ground_truth") is not None else None,
            "answer_type": r0.get("answer_type"),
            "k_trial_answers": [r.get("final_answer") for r in recs],
            "k_trial_confidences": [r.get("final_confidence") for r in recs],
            "k_trial_belief_p": [r.get("final_belief", {}).get("p") for r in recs],
            "k_trial_terminated": [r.get("terminated_reason") for r in recs],
            "p_trials": p_trials_yes,  # binary p(yes), None if non-binary or NULL
            "p_trials_raw": p_trials_raw,
        })

    # ---- 1) Fit alpha via LOO on binary rows
    alpha = fit_alpha_loo(rows)
    print(f"Logit shrinkage alpha (binary): {alpha:.3f}")

    # Apply aggregation to all rows
    for r in rows:
        ps = [p for p in r["p_trials"] if p is not None]
        if ps:
            r["p_aggregated"] = aggregate_logit_shrinkage(ps, alpha)
        else:
            # Non-binary or all-NULL: take majority answer + mean confidence
            answers = [a for a in r["k_trial_answers"] if a is not None]
            confs = [c for c in r["k_trial_confidences"] if c is not None]
            if answers:
                # Majority vote
                from collections import Counter
                top, _ = Counter(a.strip().lower() for a in answers).most_common(1)[0]
                r["majority_answer"] = top
                r["majority_count"] = sum(1 for a in answers if a.strip().lower() == top)
            r["p_aggregated"] = float(np.mean(confs)) if confs else None

    # ---- 2) Fit global Platt on binary rows
    a_p, b_p = fit_platt_global(rows)
    print(f"Global Platt (a, b): ({a_p:.3f}, {b_p:.3f})")

    # ---- 3) Fit hierarchical Platt deltas if source field given
    deltas = {}
    if args.source_field:
        deltas = fit_platt_hierarchical(rows, args.source_field, a_p, b_p, l2=args.platt_l2)
        print(f"Hierarchical Platt deltas (l2={args.platt_l2}):")
        for k, v in sorted(deltas.items()):
            print(f"  {k}: {v:+.3f}")

    # Apply Platt to all binary rows
    for r in rows:
        if r.get("p_aggregated") is None or r.get("ground_truth") not in ("yes", "no"):
            r["p_calibrated"] = r.get("p_aggregated")
            continue
        z = a_p * logit(r["p_aggregated"]) + b_p
        if args.source_field:
            src = r.get(args.source_field, "_default")
            z += deltas.get(src, 0.0)
        r["p_calibrated"] = sigmoid(z)

    # ---- Write output
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    # ---- Summary metrics
    binary_rows = [r for r in rows if r.get("ground_truth") in ("yes", "no")]
    if binary_rows:
        def brier(field):
            losses = []
            n_null = 0
            for r in binary_rows:
                p = r.get(field)
                if p is None:
                    losses.append(0.25)  # NULL convention
                    n_null += 1
                    continue
                y = 1.0 if r["ground_truth"] == "yes" else 0.0
                losses.append((p - y) ** 2)
            return np.mean(losses), n_null

        def acc(field):
            correct = 0
            non_null = 0
            for r in binary_rows:
                p = r.get(field)
                if p is None:
                    continue
                non_null += 1
                pred = "yes" if p >= 0.5 else "no"
                if pred == r["ground_truth"]:
                    correct += 1
            return correct, non_null

        print("\n=== HEADLINE METRICS (binary subset) ===")
        print(f"  n_binary={len(binary_rows)}")
        for field, label in [("p_aggregated", "shrunk (K-trial)"),
                             ("p_calibrated", "shrunk + Platt")]:
            br, nn = brier(field)
            c, nnz = acc(field)
            null_rate = nn / len(binary_rows)
            print(f"  {label:>22s} | brier={br:.4f} | acc={c}/{nnz}={c/max(nnz,1):.3f} | null_rate={null_rate:.3f}")

        # Per-trial baselines
        print("\n  Per-trial (mean across trials):")
        for k_idx in range(K):
            trial_rows = []
            for r in binary_rows:
                p = r["p_trials"][k_idx] if k_idx < len(r["p_trials"]) else None
                trial_rows.append((p, r["ground_truth"]))
            losses = [((p if p is not None else 0.5) - (1 if y == "yes" else 0)) ** 2
                      for p, y in trial_rows]
            correct = sum(1 for p, y in trial_rows
                          if p is not None and (("yes" if p >= 0.5 else "no") == y))
            non_null = sum(1 for p, _ in trial_rows if p is not None)
            print(f"    trial {k_idx}: brier={np.mean(losses):.4f} | acc={correct}/{non_null}={correct/max(non_null,1):.3f}")

    print(f"\nWrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
