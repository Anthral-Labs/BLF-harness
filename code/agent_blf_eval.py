"""
BLF-style agentic retrieval eval against our frozen GDELT corpus.

Replicates BLF (Murphy 2604.18576v2) idea #1 — a structured *linguistic belief
state* updated every turn — but adapted for our setup:

  - Frozen GDELT corpus (TF-IDF ∪ OAI-FAISS) instead of live web_search
  - Local vLLM (Qwen3.5-9B-Base or LoRA-trained adapter) instead of Gemini-3.1-Pro
  - Tool surface trimmed to: search / fetch_article / update_belief / submit_answer
  - MAX_TURNS = 10 (BLF default); turn 10 forces tool_choice=submit_answer

Belief state is NOT free-form notes. It is a JSON object with a strict schema:
  {
    "current_answer": str,           # best guess so far (yes/no for binary, string for free-form)
    "p": float ∈ [0, 1],             # probability that current_answer is correct
    "confidence_label": str,         # "low" | "medium" | "high"
    "evidence_for": list[str],       # facts supporting current_answer
    "evidence_against": list[str],   # facts undercutting current_answer
    "open_questions": list[str],     # things still uncertain
  }

Each turn the system prompt shows the LATEST belief state. The model picks ONE
tool call per turn (search to gather, fetch_article to deepen, update_belief to
refine, submit_answer to terminate). Full belief trajectory is saved per output.

Output schema (one JSON line per question):
  {
    qid, question, date_cutoff,
    final_answer, final_confidence, final_belief,
    belief_trajectory: list[belief_state],   # one per update_belief call
    turns: list[turn_record],
    terminated_reason, num_turns, wall_time_s,
  }
"""
import argparse
import hashlib
import json
import logging
import os
import pickle
import re
import time
from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import faiss
import numpy as np
import scipy.sparse
from openai import OpenAI


logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)


# -------------------------------------------------------------------
# Config
# -------------------------------------------------------------------
TFIDF_DIR = Path("/data/tfidf_index")
FAISS_INDEX = Path("/mnt/data2/openai_embed/faiss.index")
OAI_METADATA = Path("/mnt/data2/openai_embed/metadata.jsonl")
CLEANED_DIR = Path("/data/cleaned")
EMBED_MODEL = "text-embedding-3-small"
NPROBE = 32

MAX_TURNS = 10                # BLF Tmax
MAX_ARTICLE_CHARS = 3000      # cap on fetch_article body
MAX_SNIPPET_CHARS = 250       # search snippet cap
MAX_TOTAL_TOKENS = 120_000


# -------------------------------------------------------------------
# Belief state schema + helpers
# -------------------------------------------------------------------
DEFAULT_BELIEF: dict = {
    "current_answer": "(none yet)",
    "p": 0.5,
    "confidence_label": "low",
    "evidence_for": [],
    "evidence_against": [],
    "open_questions": [],
}


def normalize_belief(raw: dict) -> dict:
    """Coerce model output into the canonical schema. Non-strict — if a field
    is missing or wrongly typed, fall back to the previous default. We never
    error out on a malformed belief; we just record it."""
    b = deepcopy(DEFAULT_BELIEF)
    if not isinstance(raw, dict):
        return b
    if "current_answer" in raw:
        b["current_answer"] = str(raw["current_answer"])[:300]
    if "p" in raw:
        try:
            p = float(raw["p"])
            b["p"] = max(0.0, min(1.0, p))
        except (TypeError, ValueError):
            pass
    if "confidence_label" in raw:
        cl = str(raw["confidence_label"]).lower()
        b["confidence_label"] = cl if cl in ("low", "medium", "high") else "low"
    for k in ("evidence_for", "evidence_against", "open_questions"):
        if k in raw and isinstance(raw[k], list):
            b[k] = [str(x)[:300] for x in raw[k][:8]]  # cap 8 items, 300 chars each
    return b


def format_belief_block(b: dict) -> str:
    """Pretty-print a belief state for injection into the system message."""
    lines = [
        "=== CURRENT BELIEF STATE ===",
        f"current_answer:  {b['current_answer']}",
        f"p (probability current_answer is correct): {b['p']:.2f}",
        f"confidence_label: {b['confidence_label']}",
        "",
        "evidence_for:",
    ]
    if b["evidence_for"]:
        lines += [f"  - {x}" for x in b["evidence_for"]]
    else:
        lines.append("  (none)")
    lines.append("")
    lines.append("evidence_against:")
    if b["evidence_against"]:
        lines += [f"  - {x}" for x in b["evidence_against"]]
    else:
        lines.append("  (none)")
    lines.append("")
    lines.append("open_questions:")
    if b["open_questions"]:
        lines += [f"  - {x}" for x in b["open_questions"]]
    else:
        lines.append("  (none)")
    return "\n".join(lines)


# -------------------------------------------------------------------
# System prompt — BLF-flavored, belief-state-centric
# -------------------------------------------------------------------
SYSTEM_PROMPT = """You are a forecasting analyst. You will be given a question about an event and you must produce a calibrated answer with a probability.

You have access to a frozen news corpus from Aug 2025 through April 2026. You answer the question AS IF it were the question's creation date — articles dated on or after the cutoff are hidden from search.

== TOOLS ==
1. search(query: string, k: int = 5) — keyword search over the corpus. Returns top-k article references:
     ARTICLE#42: "Title" (2025-10-15, reuters.com)
       Snippet: first 1-2 sentences...
   Snippets are short. Use fetch_article to read more.

2. fetch_article(id: int) — fetch up to 3000 chars of full text for an article ID seen in a prior search.

3. update_belief(belief: object) — update your structured belief state. Schema:
     {
       "current_answer":     <best guess so far — "yes"/"no"/named entity/short phrase>,
       "p":                  <probability current_answer is correct, in [0,1]>,
       "confidence_label":   "low" | "medium" | "high",
       "evidence_for":       [<short fact 1>, <short fact 2>, ...],
       "evidence_against":   [<short fact 1>, ...],
       "open_questions":     [<thing you still don't know 1>, ...]
     }
   The latest belief state is shown to you in EVERY system message — you don't need to remember it.
   You MUST call update_belief at least once before submit_answer. Call it MULTIPLE times as you learn — each call OVERWRITES the previous belief.

4. submit_answer(answer: string, confidence: float) — final answer and probability that it is correct. Ends the session.

== STRATEGY ==
- Start by reading the question carefully and forming an initial belief (call update_belief on turn 1 or after the first search).
- Search for relevant news. Read snippets. fetch_article only when a snippet looks decisive.
- After every 1-2 searches, call update_belief — refine current_answer, update p, add to evidence_for/against, list any new open_questions.
- When evidence is strong, call submit_answer with the current belief's answer + p.

== SCORING (Brier) ==
Final score = -(1 - p)^2 if correct, -1 - p^2 if wrong. So:
  - High confidence (p >= 0.7) only when evidence STRONGLY supports current_answer
  - Mid confidence (0.4-0.6) for partial evidence
  - Low confidence (0.2-0.4) when uncertain — STILL submit, do not run out the clock
  - NULL (no submit) scores -0.25 — worse than ANY submitted answer at ANY confidence

== BUDGET ==
You have EXACTLY 10 tool calls. Each tool response shows [Turn N of 10 — K remaining].
On turn 10, the system FORCES tool_choice=submit_answer — you cannot skip it. If you reach turn 9 with weak evidence, use turn 9 to update_belief, then turn 10 will be your forced submit.

== IMPORTANT RULES ==
- Always call exactly one tool per turn. Do not output anything outside tool calls.
- Do NOT repeat the same or near-identical search query — rephrase or add new terms.
- Do NOT submit before calling update_belief at least once.
- Belief.current_answer must be a SHORT string. For binary questions: "yes" or "no". For free-form: the entity / number / date / short phrase that answers the question."""


TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "search",
            "description": "Search the frozen news corpus. Returns top-k article references with date, domain, and short snippet. Date-filtered to before the question's creation date.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Focused search query, 3-10 words."},
                    "k": {"type": "integer", "description": "Number of results (default 5, max 10).", "default": 5},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_article",
            "description": "Fetch up to 3000 chars of full text for an ARTICLE# id seen in a prior search.",
            "parameters": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer", "description": "ARTICLE# id from prior search"},
                },
                "required": ["id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_belief",
            "description": "Overwrite your structured belief state. The latest belief is shown to you every turn — use this tool to refine current_answer, p, evidence_for/against, and open_questions as you learn more.",
            "parameters": {
                "type": "object",
                "properties": {
                    "current_answer": {
                        "type": "string",
                        "description": "Best guess so far. For binary: 'yes' or 'no'. For free-form: short string (entity/number/date/phrase).",
                    },
                    "p": {
                        "type": "number",
                        "description": "Probability in [0,1] that current_answer is correct.",
                        "minimum": 0.0,
                        "maximum": 1.0,
                    },
                    "confidence_label": {
                        "type": "string",
                        "enum": ["low", "medium", "high"],
                    },
                    "evidence_for": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Short facts supporting current_answer.",
                    },
                    "evidence_against": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Short facts undercutting current_answer.",
                    },
                    "open_questions": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Things you still don't know that could change the answer.",
                    },
                },
                "required": ["current_answer", "p", "confidence_label"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_answer",
            "description": "Submit final answer with probability. Ends the session.",
            "parameters": {
                "type": "object",
                "properties": {
                    "answer": {"type": "string", "description": "Final answer (short)."},
                    "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                },
                "required": ["answer", "confidence"],
            },
        },
    },
]


# -------------------------------------------------------------------
# Retrieval infrastructure (lifted unchanged from agent_retrieve_eval.py)
# -------------------------------------------------------------------
@dataclass
class RetrievalCtx:
    vec: Any
    mat: Any
    docs_meta: list
    tfidf_dates: np.ndarray
    faiss_index: Any
    oai_meta: list
    oai_client: OpenAI


def load_retrieval_ctx(oai_client: OpenAI) -> RetrievalCtx:
    log.info("Loading TF-IDF + FAISS indexes...")
    with open(TFIDF_DIR / "vectorizer.pkl", "rb") as f:
        vec = pickle.load(f)
    mat = scipy.sparse.load_npz(TFIDF_DIR / "tfidf_matrix.npz")
    with open(TFIDF_DIR / "docs_meta.json") as f:
        docs_meta = json.load(f)
    tfidf_dates = np.array([d.get("date", "") for d in docs_meta])
    faiss_idx = faiss.read_index(str(FAISS_INDEX), faiss.IO_FLAG_MMAP)
    faiss.downcast_index(faiss_idx).nprobe = NPROBE
    oai_meta = []
    with open(OAI_METADATA) as f:
        for line in f:
            oai_meta.append(json.loads(line))
    log.info("  loaded.")
    return RetrievalCtx(vec, mat, docs_meta, tfidf_dates, faiss_idx, oai_meta, oai_client)


_url_to_text_cache: dict[str, str] = {}


def _load_day_texts(date_yyyymmdd: str) -> dict[str, str]:
    f = CLEANED_DIR / f"{date_yyyymmdd}_articles.json"
    if not f.exists():
        return {}
    with open(f) as fh:
        day = json.load(fh)
    return {a["url"]: a.get("text") or "" for a in day}


def get_article_text(url: str, date_yyyymmdd: str) -> str:
    if url in _url_to_text_cache:
        return _url_to_text_cache[url]
    day_map = _load_day_texts(date_yyyymmdd)
    for u, t in day_map.items():
        _url_to_text_cache[u] = t
    return _url_to_text_cache.get(url, "")


def _domain_of(url: str) -> str:
    try:
        return (urlparse(url).hostname or "").removeprefix("www.")
    except Exception:
        return ""


def retrieve(ctx: RetrievalCtx, query: str, date_cutoff: str, k: int = 5) -> list[dict]:
    """Return top-k candidate articles with date < date_cutoff (YYYY-MM-DD)."""
    cutoff_compact = date_cutoff.replace("-", "")
    TOP_K_POOL = 50

    # TF-IDF
    q_vec = ctx.vec.transform([query[:500]])
    scores = (ctx.mat @ q_vec.T).toarray().flatten()
    mask = ctx.tfidf_dates < cutoff_compact
    scores = scores * mask
    top_idx = np.argpartition(-scores, min(TOP_K_POOL, len(scores) - 1))[:TOP_K_POOL]
    top_idx = top_idx[np.argsort(-scores[top_idx])]
    tfidf_hits = [
        {"url": ctx.docs_meta[i]["url"], "date": ctx.docs_meta[i]["date"], "score": float(scores[i])}
        for i in top_idx if scores[i] > 0
    ][:TOP_K_POOL]

    # OAI embedding
    r = ctx.oai_client.embeddings.create(model=EMBED_MODEL, input=[query[:500]])
    q_emb = np.array(r.data[0].embedding, dtype=np.float32)
    q_emb = q_emb / np.linalg.norm(q_emb)

    _, ids = ctx.faiss_index.search(q_emb[None, :], TOP_K_POOL * 10)
    oai_hits = []
    for cid in ids[0]:
        if len(oai_hits) >= TOP_K_POOL:
            break
        m = ctx.oai_meta[cid]
        if m["article_date"] >= cutoff_compact:
            continue
        oai_hits.append({"url": m["article_url"], "date": m["article_date"], "chunk_id": int(cid)})

    seen = set()
    cands = []
    for h in tfidf_hits + oai_hits:
        if h["url"] in seen:
            continue
        seen.add(h["url"])
        cands.append(h)
    return cands[:k * 3]


def build_search_response(ctx: RetrievalCtx, query: str, date_cutoff: str, k: int, seen_articles: dict[int, dict], next_id_holder: list[int]) -> str:
    cands = retrieve(ctx, query, date_cutoff, k=k)
    seen_hashes = {a["content_hash"] for a in seen_articles.values()}
    out_refs = []

    for c in cands:
        if len(out_refs) >= k:
            break
        text = get_article_text(c["url"], str(c["date"]))
        if not text or len(text) < 200:
            continue
        h = hashlib.sha1(text[:200].lower().encode()).hexdigest()
        if h in seen_hashes:
            continue
        seen_hashes.add(h)

        aid = next_id_holder[0]
        next_id_holder[0] += 1
        seen_articles[aid] = {
            "id": aid,
            "url": c["url"],
            "date": str(c["date"]),
            "domain": _domain_of(c["url"]),
            "content_hash": h,
            "full_text": text[:MAX_ARTICLE_CHARS],
        }
        snippet = text[:MAX_SNIPPET_CHARS].replace("\n", " ").strip()
        first_line = text.split("\n", 1)[0].strip()
        title = first_line[:100] if first_line else (text[:100] or "(no title)")
        out_refs.append(
            f"ARTICLE#{aid}: \"{title}\" ({c['date']}, {_domain_of(c['url'])})\n  Snippet: {snippet}..."
        )

    if not out_refs:
        return f"No results found for query: {query!r}."
    tail = "\n\n(Next: call update_belief to refine your belief state, OR fetch_article on the most relevant result, OR submit_answer if you have enough.)"
    return "Search results:\n\n" + "\n\n".join(out_refs) + tail


# -------------------------------------------------------------------
# Agent loop
# -------------------------------------------------------------------
@dataclass
class AgentState:
    question: str
    date_cutoff: str
    belief: dict = field(default_factory=lambda: deepcopy(DEFAULT_BELIEF))
    belief_trajectory: list = field(default_factory=list)
    seen_articles: dict[int, dict] = field(default_factory=dict)
    next_id: list[int] = field(default_factory=lambda: [1])
    turns: list[dict] = field(default_factory=list)
    final_answer: str | None = None
    final_confidence: float | None = None
    terminated_reason: str = ""


def run_agent(vllm_client: OpenAI, model: str, ctx: RetrievalCtx, question_prompt: str, date_cutoff: str) -> AgentState:
    state = AgentState(question=question_prompt, date_cutoff=date_cutoff)

    for turn_i in range(MAX_TURNS):
        # System message: base prompt + cutoff + LATEST belief state
        system_parts = [
            SYSTEM_PROMPT,
            f"\n\n=== QUESTION CREATION DATE (cutoff) === {date_cutoff}",
            "\n\n" + format_belief_block(state.belief),
        ]
        # Budget pressure
        turns_left = MAX_TURNS - turn_i
        if turn_i == MAX_TURNS - 1:
            system_parts.append(
                "\n\n=== FINAL TURN ===\n"
                f"This is turn {MAX_TURNS} of {MAX_TURNS}. The system has constrained tool_choice "
                "to submit_answer — you MUST submit. Use the p and current_answer from your belief state, or refine "
                "with last-second judgement. NULL scores -0.25, worse than ANY submitted guess."
            )
        elif turn_i >= MAX_TURNS - 3:
            system_parts.append(
                f"\n\n=== BUDGET WARNING === You have {turns_left} tool calls remaining. "
                f"Move toward submit_answer. On turn {MAX_TURNS} the system will FORCE submit. "
                "If you don't have an update_belief call yet, do it now."
            )

        messages = [
            {"role": "system", "content": "".join(system_parts)},
            {"role": "user", "content": question_prompt},
        ]
        for t in state.turns:
            if t.get("tool_response") and t.get("raw_tool_call"):
                messages.append({"role": "assistant", "content": None, "tool_calls": [t["raw_tool_call"]]})
                messages.append({"role": "tool", "content": t["tool_response"], "tool_call_id": t["raw_tool_call"]["id"]})

        # Force submit_answer on the final turn
        tool_choice = (
            {"type": "function", "function": {"name": "submit_answer"}}
            if turn_i == MAX_TURNS - 1
            else "auto"
        )

        try:
            resp = vllm_client.chat.completions.create(
                model=model,
                messages=messages,
                tools=TOOL_SCHEMAS,
                tool_choice=tool_choice,
                temperature=0.0,
                max_tokens=2048,
            )
        except Exception as e:
            state.terminated_reason = f"model_error: {e}"
            return state

        choice = resp.choices[0]
        tool_calls = choice.message.tool_calls or []
        if not tool_calls:
            state.terminated_reason = "no_tool_call"
            state.turns.append({"turn": turn_i, "action": "no_tool_call", "content": choice.message.content})
            return state

        tc = tool_calls[0]
        fn_name = tc.function.name
        try:
            args = json.loads(tc.function.arguments)
        except Exception:
            args = {}

        turn_entry = {
            "turn": turn_i,
            "action": fn_name,
            "args": args,
            "raw_tool_call": {
                "id": tc.id,
                "type": "function",
                "function": {"name": fn_name, "arguments": tc.function.arguments},
            },
        }

        if fn_name == "search":
            query = args.get("query", "")
            k = int(args.get("k") or 5)
            k = min(max(k, 1), 10)
            response = build_search_response(ctx, query, date_cutoff, k, state.seen_articles, state.next_id)
            turn_entry["tool_response"] = response

        elif fn_name == "fetch_article":
            aid = int(args.get("id") or -1)
            art = state.seen_articles.get(aid)
            if not art:
                turn_entry["tool_response"] = f"Error: ARTICLE#{aid} not found. Valid IDs: {sorted(state.seen_articles)[-10:]}"
            else:
                turn_entry["tool_response"] = f"ARTICLE#{aid} (full text):\n\n{art['full_text']}"

        elif fn_name == "update_belief":
            new_belief = normalize_belief(args)
            state.belief = new_belief
            state.belief_trajectory.append({"turn": turn_i, **new_belief})
            turn_entry["tool_response"] = (
                "Belief updated. The new belief state will be shown in your next system message. "
                f"current_answer={new_belief['current_answer']!r}, p={new_belief['p']:.2f}, "
                f"confidence={new_belief['confidence_label']}."
            )

        elif fn_name == "submit_answer":
            state.final_answer = str(args.get("answer", "")).strip()
            try:
                conf = float(args.get("confidence", 0.5))
            except Exception:
                conf = 0.5
            state.final_confidence = max(0.0, min(1.0, conf))
            state.terminated_reason = "submit_answer"
            state.turns.append(turn_entry)
            return state

        else:
            turn_entry["tool_response"] = f"Error: unknown tool {fn_name!r}"

        # Tag with turn position
        if "tool_response" in turn_entry:
            turn_tag = f"[Turn {turn_i + 1} of {MAX_TURNS} — {MAX_TURNS - turn_i - 1} remaining]"
            if turn_i == MAX_TURNS - 2:
                turn_tag += " — NEXT TURN IS FORCED SUBMIT"
            turn_entry["tool_response"] = f"{turn_tag}\n{turn_entry['tool_response']}"

        state.turns.append(turn_entry)

    state.terminated_reason = "max_turns"
    return state


# -------------------------------------------------------------------
# Main
# -------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", required=True, help="JSONL with {qid, question_text, date_cutoff} per line")
    parser.add_argument("--output", required=True, help="Per-question result JSONL")
    parser.add_argument("--vllm-base-url", default="http://localhost:8000/v1")
    parser.add_argument("--model", default="Qwen/Qwen3.5-9B-Base")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    OUT = Path(args.output)
    OUT.parent.mkdir(parents=True, exist_ok=True)

    # Resume support
    done_qids: set = set()
    if OUT.exists() and OUT.stat().st_size > 0:
        with open(OUT) as f:
            for line in f:
                try:
                    done_qids.add(json.loads(line).get("qid"))
                except json.JSONDecodeError:
                    pass
        log.info("Resume: %d qids already in output, will skip", len(done_qids))

    log.info("Loading questions...")
    all_rows = [json.loads(line) for line in open(args.questions)]
    if args.limit:
        all_rows = all_rows[:args.limit]
    rows = [r for r in all_rows if r.get("qid") not in done_qids]
    log.info("  %d total, %d remaining after skipping completed", len(all_rows), len(rows))

    oai_client = OpenAI()
    vllm_client = OpenAI(base_url=args.vllm_base_url, api_key="EMPTY")
    ctx = load_retrieval_ctx(oai_client)

    t0 = time.time()
    with open(OUT, "a") as fout:
        for i, q in enumerate(rows):
            t_start = time.time()
            state = run_agent(
                vllm_client, args.model, ctx,
                question_prompt=q["question_text"],
                date_cutoff=q["date_cutoff"],
            )
            out = {
                "qid": q.get("qid"),
                "question": q.get("question_text", "")[:500],
                "date_cutoff": q["date_cutoff"],
                "ground_truth": q.get("ground_truth"),
                "final_answer": state.final_answer,
                "final_confidence": state.final_confidence,
                "final_belief": state.belief,
                "belief_trajectory": state.belief_trajectory,
                "terminated_reason": state.terminated_reason,
                "num_turns": len(state.turns),
                "seen_article_ids": sorted(state.seen_articles.keys()),
                "seen_article_urls": {aid: art["url"] for aid, art in state.seen_articles.items()},
                "turns": [
                    {k: v for k, v in t.items() if k != "raw_tool_call"}
                    for t in state.turns
                ],
                "wall_time_s": round(time.time() - t_start, 2),
            }
            fout.write(json.dumps(out) + "\n")
            fout.flush()
            log.info(
                "  [%d/%d] qid=%s answer=%r conf=%s belief.p=%.2f turns=%d (%.1fs)",
                i + 1, len(rows), q.get("qid"),
                state.final_answer, state.final_confidence,
                state.belief["p"], len(state.turns),
                time.time() - t_start,
            )
    log.info("Done in %.0f min", (time.time() - t0) / 60)


if __name__ == "__main__":
    main()
