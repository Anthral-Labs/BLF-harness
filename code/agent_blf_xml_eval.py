"""
BLF-style agentic forecasting harness — XML-tag flavor.

Why XML tags instead of OpenAI tool calling:
  - Works on Qwen3.5-9B-Base (no instruct tuning, no tool training).
  - Compatible with the Phase 1/2/3 GRPO LoRA adapters which were trained to
    emit `<answer>` and `<probability>` tags. Adding `<search>`, `<belief>`,
    `<fetch>`, `<submit>` extends the same vocabulary the adapters already know.
  - Clean train/eval parity: a future Phase 4 GRPO run can train on the
    full XML trajectory format used here.
  - We control the format end-to-end — no dependence on vLLM tool parsers.

Per turn:
  1. Build a prompt: system + question + cutoff + belief state + trajectory
     so far + a "What is your next action?" cue.
  2. Single chat completion call to vLLM with stop sequences for closing tags.
  3. Regex-parse the emitted action tag; execute its effect; record observation.
  4. Repeat until <submit> or MAX_TURNS.

Action grammar (one tag per turn):
  <search>QUERY_TEXT</search>
  <fetch>ARTICLE_ID</fetch>
  <belief>{json belief state}</belief>
  <submit>{"answer":"...","confidence":...}</submit>

Belief state JSON (BLF-flavored):
  {
    "current_answer":   <short string>,
    "p":                <float 0-1>,
    "confidence_label": "low" | "medium" | "high",
    "evidence_for":     [<short fact>, ...],
    "evidence_against": [<short fact>, ...],
    "open_questions":   [<thing still uncertain>, ...]
  }

Output JSON (one line per question):
  {qid, question, date_cutoff, ground_truth,
   final_answer, final_confidence, final_belief, belief_trajectory,
   turns: [{turn, action, raw, args/query/id, observation}, ...],
   terminated_reason, num_turns, wall_time_s}
"""
import argparse
import hashlib
import json
import logging
import os
import pickle
import re
import time
from copy import deepcopy
from dataclasses import dataclass, field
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

MAX_TURNS = 10                # BLF default
MAX_ARTICLE_CHARS = 3000      # cap on fetch full text
MAX_SNIPPET_CHARS = 250       # search snippet cap
COMPLETION_MAX_TOKENS = 2048  # per turn — enough for one tag, sometimes JSON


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


def normalize_belief(raw: Any) -> dict:
    """Coerce arbitrary input into the canonical belief schema. Never errors."""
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
            b[k] = [str(x)[:300] for x in raw[k][:8]]
    return b


def format_belief_block(b: dict) -> str:
    lines = [
        "=== CURRENT BELIEF STATE ===",
        f"current_answer: {b['current_answer']}",
        f"p: {b['p']:.2f}    confidence_label: {b['confidence_label']}",
        "evidence_for:",
    ]
    lines += [f"  - {x}" for x in b["evidence_for"]] or ["  (none)"]
    lines.append("evidence_against:")
    lines += [f"  - {x}" for x in b["evidence_against"]] or ["  (none)"]
    lines.append("open_questions:")
    lines += [f"  - {x}" for x in b["open_questions"]] or ["  (none)"]
    return "\n".join(lines)


# -------------------------------------------------------------------
# Action parser — XML tags
# -------------------------------------------------------------------
ACTION_TAGS = ("search", "fetch", "belief", "submit")

# We attempt to match each tag form; first match wins
_ACTION_PATTERNS = {
    name: re.compile(rf"<{name}>(.*?)</{name}>", re.IGNORECASE | re.DOTALL)
    for name in ACTION_TAGS
}


def parse_action(text: str) -> tuple[str | None, str | None]:
    """Return (action_name, inner_content) or (None, None) if no tag found."""
    earliest = None
    for name, pat in _ACTION_PATTERNS.items():
        m = pat.search(text)
        if m:
            if earliest is None or m.start() < earliest[1]:
                earliest = (name, m.start(), m.group(1).strip())
    if earliest is None:
        return None, None
    return earliest[0], earliest[2]


def safe_json_load(s: str) -> Any:
    """Lenient JSON load — strip code fences, single→double quotes fallback."""
    s = s.strip()
    # Strip ``` code fences
    s = re.sub(r"^```(?:json)?\s*", "", s)
    s = re.sub(r"\s*```$", "", s)
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass
    # Try replacing single quotes with double
    try:
        return json.loads(s.replace("'", '"'))
    except json.JSONDecodeError:
        pass
    return None


# -------------------------------------------------------------------
# System prompt
# -------------------------------------------------------------------
_SYSTEM_PROMPT_HEAD = """You are a forecasting analyst. You will be given a question about an event. You answer AS IF it were the question's creation date — news articles published on or after that date are hidden from your search.

You work in TURNS. On each turn, emit EXACTLY ONE XML tag — no preamble, no commentary, no markdown fences. The tag MUST be one of:

  <search>your query text</search>
      Searches the news corpus. Returns top-5 article references with date, source, 250-char snippet.
      Each result has an ARTICLE# id you can use later.

  <fetch>ARTICLE_ID</fetch>
      Fetches up to 3000 characters of full text for an ARTICLE# id from a prior search.

  <belief>JSON_BELIEF_STATE</belief>
      Updates your structured belief state. The JSON object inside <belief> must have these keys:
        current_answer   : your best guess so far — yes/no for binary, or short string
        p                : probability current_answer is correct, in [0, 1]
        confidence_label : "low" | "medium" | "high"
        evidence_for     : list of short facts supporting current_answer
        evidence_against : list of short facts undercutting current_answer
        open_questions   : list of things you still don't know
      Example:
        <belief>{"current_answer": "yes", "p": 0.65, "confidence_label": "medium", "evidence_for": ["X happened"], "evidence_against": [], "open_questions": ["whether Y will happen"]}</belief>
      You MUST call <belief> at least once before <submit>. Belief is shown back to you each turn.

  <submit>JSON_FINAL</submit>
      Submits final answer + probability. The JSON object inside <submit> must have keys "answer" and "confidence". Example:
        <submit>{"answer": "yes", "confidence": 0.7}</submit>
      Ends the session.

SCORING:
Your final answer is scored with the BRIER rule:
  - score = -(1 - p)^2 if correct
  - score = -1 - p^2   if wrong
A NULL submit (failure to submit at all) scores -0.25 — worse than ANY submit at any p.

STRATEGY:
- Read the question. Form an initial belief (<belief>) within the first 1-2 turns.
- Search the corpus. Read snippets. <fetch> for full text only when a snippet looks decisive.
- After every 1-2 searches, refine your belief with <belief>.
- When evidence is sufficient, <submit>.

BUDGET: You have """

_SYSTEM_PROMPT_TAIL = """ turns total. Each turn you emit one tag. On the FINAL turn the harness will only accept <submit> — plan accordingly. NULL is the worst outcome.

FORMAT REMINDERS:
- Output ONE tag per turn. Nothing outside the tag.
- Do NOT repeat near-identical search queries.
- Belief.current_answer is a SHORT string. For binary: "yes" or "no". For free-form: name/number/date/short phrase."""


def build_system_prompt() -> str:
    return _SYSTEM_PROMPT_HEAD + str(MAX_TURNS) + _SYSTEM_PROMPT_TAIL


# -------------------------------------------------------------------
# Retrieval (lifted from agent_retrieve_eval.py)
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


def build_search_results_block(ctx: RetrievalCtx, query: str, date_cutoff: str, k: int,
                               seen_articles: dict[int, dict], next_id_holder: list[int]) -> str:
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
        return f"(no results for query: {query!r})"
    return "\n\n".join(out_refs)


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


def build_turn_prompt(state: AgentState, turn_i: int) -> list[dict]:
    """Compose the messages list for a single turn."""
    sys = [build_system_prompt()]
    sys.append(f"\n\n=== QUESTION CREATION DATE (cutoff for search) === {state.date_cutoff}")
    sys.append("\n\n" + format_belief_block(state.belief))

    turns_left = MAX_TURNS - turn_i
    if turn_i == MAX_TURNS - 1:
        sys.append(
            "\n\n=== FINAL TURN ===\nThis is your last turn. You MUST emit <submit>. "
            "If your belief is uncertain, submit at low confidence (e.g., 0.2-0.4). "
            "NULL scores -0.25 — worse than any submitted answer."
        )
    elif turn_i >= MAX_TURNS - 3:
        sys.append(
            f"\n\n=== BUDGET WARNING === You have {turns_left} turns remaining. "
            "Move toward <submit>. If you don't have a <belief> yet, do it next turn."
        )

    # Trajectory: all prior (action, observation) pairs
    traj_lines = []
    for t in state.turns:
        traj_lines.append(f"--- Turn {t['turn'] + 1} ---")
        traj_lines.append(f"YOU: {t.get('raw', '')[:600]}")
        if t.get("observation"):
            traj_lines.append(f"OBSERVATION:\n{t['observation'][:1500]}")
    if traj_lines:
        sys.append("\n\n=== TRAJECTORY SO FAR ===\n" + "\n".join(traj_lines))

    sys.append(f"\n\n=== TURN {turn_i + 1} of {MAX_TURNS} ===")
    if turn_i == MAX_TURNS - 1:
        sys.append("\nEmit <submit>...</submit> NOW.")
    else:
        sys.append("\nWhat is your next action? Emit ONE XML tag — search/fetch/belief/submit.")

    return [
        {"role": "system", "content": "".join(sys)},
        {"role": "user", "content": state.question},
    ]


def execute_action(action: str, content: str, state: AgentState, ctx: RetrievalCtx) -> tuple[str, dict]:
    """Run the action; return (observation_text, parsed_args_dict). Always succeeds."""
    parsed: dict = {}
    if action == "search":
        query = content.strip()
        parsed = {"query": query}
        if not query:
            return "(empty search query — skip)", parsed
        results = build_search_results_block(ctx, query, state.date_cutoff, k=5,
                                             seen_articles=state.seen_articles,
                                             next_id_holder=state.next_id)
        return f"Search results for {query!r}:\n{results}", parsed

    if action == "fetch":
        # Accept any of: "6", "ARTICLE#6", "article 6", " #6 " — extract first integer
        m = re.search(r"\d+", content)
        if not m:
            return f"(invalid fetch id: {content!r} — could not parse integer)", {"id": content}
        aid = int(m.group(0))
        parsed = {"id": aid}
        art = state.seen_articles.get(aid)
        if not art:
            return f"(no ARTICLE#{aid} in your prior searches; valid IDs: {sorted(state.seen_articles)[-10:]})", parsed
        return f"ARTICLE#{aid} full text:\n{art['full_text']}", parsed

    if action == "belief":
        raw = safe_json_load(content)
        new_belief = normalize_belief(raw if isinstance(raw, dict) else {})
        state.belief = new_belief
        parsed = {"belief": new_belief, "raw": content[:500]}
        return f"Belief updated: current_answer={new_belief['current_answer']!r}, p={new_belief['p']:.2f}, conf={new_belief['confidence_label']}", parsed

    if action == "submit":
        raw = safe_json_load(content)
        if isinstance(raw, dict):
            state.final_answer = str(raw.get("answer", "")).strip()
            try:
                conf = float(raw.get("confidence", 0.5))
            except (TypeError, ValueError):
                conf = 0.5
            state.final_confidence = max(0.0, min(1.0, conf))
        else:
            state.final_answer = None
            state.final_confidence = None
        parsed = {"answer": state.final_answer, "confidence": state.final_confidence, "raw": content[:500]}
        return "(submitted)", parsed

    return f"(unknown action {action!r})", {}


def run_agent(vllm_client: OpenAI, model: str, ctx: RetrievalCtx,
              question_prompt: str, date_cutoff: str,
              temperature: float = 0.0, seed: int | None = None) -> AgentState:
    state = AgentState(question=question_prompt, date_cutoff=date_cutoff)

    stop_seqs = [f"</{tag}>" for tag in ACTION_TAGS]

    for turn_i in range(MAX_TURNS):
        messages = build_turn_prompt(state, turn_i)

        try:
            kwargs = dict(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=COMPLETION_MAX_TOKENS,
                stop=stop_seqs,
            )
            if seed is not None:
                kwargs["seed"] = seed + turn_i  # vary per turn so trajectory branches
            resp = vllm_client.chat.completions.create(**kwargs)
        except Exception as e:
            state.terminated_reason = f"model_error: {e}"
            return state

        raw_text = (resp.choices[0].message.content or "")
        # vLLM's stop strips the matched stop sequence — re-append it for clean parsing
        # (we only stop on closing tags, so reconstruct based on which we likely emitted)
        finish_reason = resp.choices[0].finish_reason
        # Add back the closing tag if model produced an opening tag and got stopped on it
        for tag in ACTION_TAGS:
            if f"<{tag}>" in raw_text and f"</{tag}>" not in raw_text:
                raw_text = raw_text + f"</{tag}>"
                break

        action, content = parse_action(raw_text)

        turn_entry = {
            "turn": turn_i,
            "raw": raw_text[:1200],
            "finish_reason": finish_reason,
            "action": action,
        }

        if action is None:
            # No valid tag — record as parse_failure
            turn_entry["observation"] = "(no valid action tag found in your response — emit ONE of <search>...</search>, <fetch>...</fetch>, <belief>...</belief>, <submit>...</submit>)"
            state.turns.append(turn_entry)
            # Don't terminate — give the model another shot, unless we're on the last turn
            if turn_i == MAX_TURNS - 1:
                state.terminated_reason = "no_tool_call_on_final_turn"
                return state
            continue

        observation, parsed = execute_action(action, content, state, ctx)
        turn_entry["observation"] = observation
        turn_entry["args"] = parsed

        if action == "belief":
            state.belief_trajectory.append({"turn": turn_i, **state.belief})

        state.turns.append(turn_entry)

        if action == "submit":
            state.terminated_reason = "submit"
            return state

    # Fallback: agent ran out of turns without explicit submit. If we have any
    # belief state (current_answer != default), derive a submit from it. Otherwise
    # leave final_answer/confidence as None (NULL outcome).
    if state.belief["current_answer"] != DEFAULT_BELIEF["current_answer"]:
        state.final_answer = state.belief["current_answer"]
        state.final_confidence = state.belief["p"]
        state.terminated_reason = "max_turns_belief_fallback"
    else:
        state.terminated_reason = "max_turns_no_belief"
    return state


# -------------------------------------------------------------------
# Main
# -------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--vllm-base-url", default="http://localhost:8000/v1")
    parser.add_argument("--model", default="Qwen/Qwen3.5-9B-Base")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="Sampling temperature. Use 0.0 for K=1 deterministic, 0.7 for K-trial diversity.")
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed for vLLM. Used with temperature>0 for K-trial diversity.")
    args = parser.parse_args()

    OUT = Path(args.output)
    OUT.parent.mkdir(parents=True, exist_ok=True)

    done_qids: set = set()
    if OUT.exists() and OUT.stat().st_size > 0:
        with open(OUT) as f:
            for line in f:
                try:
                    done_qids.add(json.loads(line).get("qid"))
                except json.JSONDecodeError:
                    pass
        log.info("Resume: %d qids already in output, skipping", len(done_qids))

    log.info("Loading questions...")
    all_rows = [json.loads(l) for l in open(args.questions)]
    if args.limit:
        all_rows = all_rows[:args.limit]
    rows = [r for r in all_rows if r.get("qid") not in done_qids]
    log.info("  %d total, %d remaining", len(all_rows), len(rows))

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
                temperature=args.temperature,
                seed=args.seed,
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
                "turns": state.turns,
                "wall_time_s": round(time.time() - t_start, 2),
            }
            fout.write(json.dumps(out) + "\n")
            fout.flush()
            log.info(
                "  [%d/%d] qid=%s answer=%r conf=%s belief.p=%.2f turns=%d (%.1fs) reason=%s",
                i + 1, len(rows), q.get("qid"),
                state.final_answer, state.final_confidence,
                state.belief["p"], len(state.turns),
                time.time() - t_start, state.terminated_reason,
            )
    log.info("Done in %.0f min", (time.time() - t0) / 60)


if __name__ == "__main__":
    main()
