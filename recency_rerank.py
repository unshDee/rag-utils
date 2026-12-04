"""
Recency-aware rescoring: read the query's time intent, then blend relevance with age.

The failure this fixes: someone asks "what's the current refund window?" and the top hit
is the 2021 policy, because the 2021 doc and the 2026 doc say almost the same thing and
the old one happens to share one more keyword. Embeddings have no idea what year it is.
The generator then gets both versions, picks one, and you get a confident wrong answer
that cites a real document. Most corpora that live long enough (policies, runbooks,
pricing pages, API docs) end up full of these near-duplicate versions.

The obvious fix, always multiplying by a freshness decay, breaks the other half of the
queries: "what was the refund window in 2021?" now returns 2026, and an evergreen
explainer from 2019 loses to a thin blog post from last week. So the blend depends on
the query:

  - recent  : "latest", "current", "now", "still", ... -> heavy recency weight
  - range   : "in 2021", "before 2024", "since 2023", "between 2020 and 2022", "last
              year" -> chunks outside the window get a soft penalty, decay is measured
              from the end of the window, not from today
  - neutral : nothing temporal -> a small recency weight, basically a tie-breaker

score = rel * ((1 - w) + w * 0.5 ** (age_days / half_life)), with rel the retriever score
scaled by the max in the list. multiplicative on purpose: the additive version
((1 - w) * rel + w * decay) let a brand new chunk about API key rotation beat the actual
rate limit doc on "latest rate limit", fresh junk shouldn't outrank anything. Same shape as the time-based priors from Li & Croft
(CIKM 2003, "Time-based language models") and the simple recency prior in Grofsky 2025
(https://arxiv.org/abs/2509.19376), which beat a much fancier trend detector. TempRALM
(Gade & Jetcheva 2024, https://arxiv.org/abs/2401.13222) does the same thing inside the
retriever, and Re3 (https://arxiv.org/abs/2509.01306) argues for keeping relevance and
recency as separate signals, which is what the blend does.

Optional supersession: give it a key that names "the same document, different version"
(policy name, doc_id, url) and only the newest version of each survives, so the LLM
never sees two contradicting versions side by side. Skipped for range queries, since
there the old version is the answer.

Intent detection is regex, on purpose: it's free, it's per query, and you can read why
it fired (it's in the output). Swap `temporal_intent` for an LLM call if your users
phrase time in ways the patterns miss.

Requires: stdlib only

Usage:
    python recency_rerank.py --demo
    python recency_rerank.py results.json --query "current refund window?" --out reranked.json
    python recency_rerank.py results.json --query "..." --date-key updated_at --half-life 90
    python recency_rerank.py results.json --query "..." --supersede-key doc_id

    from recency_rerank import rerank, temporal_intent
    intent = temporal_intent("what was the limit before 2024?")   # mode=range, end=2023-12-31
    ranked = rerank(results, query, half_life_days=180, supersede_key="doc_id")
"""

import re
import json
import logging
import argparse
from datetime import date, datetime, timezone
from typing import Any

log = logging.getLogger("recency_rerank")
logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")

# a year fits docs that get revised on a yearly-ish cycle (policies, pricing, API docs).
# news or incident data wants days to weeks, Grofsky used 14. tune this per corpus, it
# matters more than the weights
DEFAULT_HALF_LIFE_DAYS = 365

# with a "latest/current" cue, half the score is freshness. lower it and a much more
# relevant old doc still wins, which you want if your date field is noisy
RECENT_WEIGHT = 0.5

# no time cue: just a tie-breaker between near-identical versions. keep it small or
# evergreen explainers get buried under whatever was written last week
NEUTRAL_WEIGHT = 0.1

# multiplier for chunks outside an explicit range. soft, not a filter: chunk dates are
# usually "file modified", and a 2023 doc can describe 2021 just fine
OUT_OF_RANGE_PENALTY = 0.3

# undated chunks sit in the middle instead of being treated as brand new or ancient.
# a missing date is a metadata bug, not evidence either way
MISSING_DATE_DECAY = 0.5

# first one found on the chunk (or chunk["metadata"]) wins
DATE_KEYS = ("date", "updated_at", "last_modified", "modified", "published", "published_at", "created_at")

_YEAR = r"(19[89]\d|20\d\d)"
_RECENT = re.compile(
    r"\b(latest|newest|current(?:ly)?|now|nowadays|today|most recent|recent(?:ly)?|"
    r"up[- ]to[- ]date|these days|anymore|still|right now)\b", re.I)
# "new" is left out on purpose, it fires on "new york" and "new user signup"


def parse_date(v: Any) -> date | None:
    if v is None or v == "":
        return None
    if isinstance(v, (int, float)):
        # epoch seconds, or millis if it's huge
        return datetime.fromtimestamp(v / 1000 if v > 1e11 else v, tz=timezone.utc).date()
    s = str(v).strip()
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00")).date()
    except ValueError:
        pass
    m = re.match(r"^(\d{4})(?:[-/](\d{1,2}))?", s)  # "2024", "2024-06", "2024/06/..."
    if m:
        return date(int(m.group(1)), int(m.group(2) or 1), 1)
    return None


def get_date(chunk: dict, date_key: str | None = None) -> date | None:
    keys = (date_key,) if date_key else DATE_KEYS
    for src in (chunk, chunk.get("metadata") or {}):
        for k in keys:
            if k in src:
                d = parse_date(src[k])
                if d:
                    return d
    return None


def temporal_intent(query: str, today: date | None = None) -> dict[str, Any]:
    """
    -> {"mode": recent|range|neutral, "start": date|None, "end": date|None, "recent": bool, "why": str}

    gotcha: product names with years ("Office 2019", "SQL Server 2022") read as a range.
    the penalty is soft so it degrades instead of breaking, but if your corpus is full of
    those, strip them from the query before calling this
    """
    today = today or date.today()
    q = query.lower()
    recent = bool(_RECENT.search(q))
    start = end = None
    why = ""

    if m := re.search(rf"\b(?:between|from)\s+{_YEAR}\s+(?:and|to|-)\s+{_YEAR}\b", q) or \
            re.search(rf"\b{_YEAR}\s*(?:-|to|\u2013)\s*{_YEAR}\b", q):
        a, b = sorted(int(x) for x in m.groups())
        start, end, why = date(a, 1, 1), date(b, 12, 31), m.group(0)
    elif m := re.search(rf"\b(since|after|from)\s+{_YEAR}\b", q):
        y = int(m.group(2)) + (m.group(1) == "after")
        start, why = date(y, 1, 1), m.group(0)
    elif m := re.search(rf"\b(before|prior to|until|through|up to)\s+{_YEAR}\b", q):
        y = int(m.group(2)) - (m.group(1) in ("before", "prior to"))
        end, why = date(y, 12, 31), m.group(0)
    elif m := re.search(r"\blast year\b", q):
        start, end, why = date(today.year - 1, 1, 1), date(today.year - 1, 12, 31), m.group(0)
    elif m := re.search(r"\bthis year\b", q):
        start, end, why = date(today.year, 1, 1), today, m.group(0)
    elif m := re.search(rf"\b{_YEAR}\b", q):
        y = int(m.group(1))
        start, end, why = date(y, 1, 1), date(y, 12, 31), m.group(0)

    if start or end:
        mode = "range"
    elif recent:
        mode, why = "recent", _RECENT.search(q).group(0)
    else:
        mode = "neutral"
    return {"mode": mode, "start": start, "end": end, "recent": recent, "why": why}


def decay(d: date | None, ref: date, half_life_days: float) -> float:
    if d is None:
        return MISSING_DATE_DECAY
    # future dates are almost always typos or timezone junk, treat them as fresh
    age = max(0, (ref - d).days)
    return 0.5 ** (age / half_life_days)


def supersede(chunks: list[dict], key: str, date_key: str | None = None) -> list[dict]:
    """keep only chunks from the newest dated version per `key`. chunks without the key or
    without a date are left alone, guessing there drops real content"""
    newest: dict[str, date] = {}
    for c in chunks:
        k, d = c.get(key), get_date(c, date_key)
        if k is not None and d and d > newest.get(k, date.min):
            newest[k] = d
    out = [c for c in chunks
           if c.get(key) is None or get_date(c, date_key) is None or get_date(c, date_key) == newest.get(c.get(key))]
    if len(out) < len(chunks):
        log.info(f"supersede: dropped {len(chunks) - len(out)} older versions by '{key}'")
    return out


def rerank(
    results: list[dict[str, Any]],
    query: str,
    today: date | None = None,
    half_life_days: float = DEFAULT_HALF_LIFE_DAYS,
    recent_weight: float = RECENT_WEIGHT,
    neutral_weight: float = NEUTRAL_WEIGHT,
    out_of_range_penalty: float = OUT_OF_RANGE_PENALTY,
    supersede_key: str | None = None,
    date_key: str | None = None,
    score_key: str = "score",
) -> list[dict[str, Any]]:
    """
    results: retriever/reranker output, each with a score and somewhere a date. returns
    copies sorted by the new score, written to `score_key` (original kept as score_raw)
    so context_window_packer.py picks it up as is.
    """
    if not results:
        return []
    today = today or date.today()
    intent = temporal_intent(query, today)

    if supersede_key and intent["mode"] != "range":
        results = supersede(results, supersede_key, date_key)

    raw = [float(r.get(score_key, 0.0)) for r in results]
    # scale by the max, not min-max: with min-max the worst hit is always 0 and the best
    # always 1, so a 0.80 vs 0.76 near-tie becomes a 1 vs 0 blowout and recency can't
    # touch it. lo drops below 0 only for raw logits (cross-encoders), then it's min-max
    lo = min(0.0, min(raw))
    span = (max(raw) - lo) or 1.0

    w = recent_weight if intent["recent"] else neutral_weight
    # for "before 2024" the freshest relevant thing is end of 2023, not today
    ref = min(intent["end"], today) if intent["end"] else today

    out = []
    for r, s in zip(results, raw):
        d = get_date(r, date_key)
        rel = (s - lo) / span
        dec = decay(d, ref, half_life_days)
        # recency can only shrink a score, never lift an irrelevant chunk past a relevant one
        final = rel * ((1 - w) + w * dec)
        in_range = True
        if intent["mode"] == "range" and d is not None:
            in_range = (intent["start"] is None or d >= intent["start"]) and (intent["end"] is None or d <= intent["end"])
            if not in_range:
                final *= out_of_range_penalty
        out.append({**r, "score_raw": s, score_key: round(final, 6),
                    "_recency": {"date": d.isoformat() if d else None, "rel": round(rel, 4),
                                 "decay": round(dec, 4), "in_range": in_range}})

    out.sort(key=lambda x: -x[score_key])
    n_undated = sum(1 for o in out if o["_recency"]["date"] is None)
    log.info(f"intent={intent['mode']} ({intent['why'] or '-'}), w={w}, ref={ref}, "
             f"{len(out)} results, {n_undated} undated")
    if n_undated > len(out) / 2:
        log.warning("most results have no date, recency can't do much. check --date-key")
    return out


# --- demo ------------------------------------------------------------------------

_TODAY = date(2026, 12, 1)  # pinned so the demo numbers don't drift

_DOCS = {
    "refund_2021": ("refund-policy", "2021-03-10", "Refunds are accepted within 14 days of purchase with the original receipt."),
    "refund_2024": ("refund-policy", "2024-06-01", "Refunds are accepted within 30 days of purchase."),
    "refund_2026": ("refund-policy", "2026-09-15", "Refunds are accepted within 45 days of purchase, no receipt needed."),
    "ship_2026": ("shipping", "2026-10-02", "Standard shipping takes 3 to 5 business days."),
    "rl_2023": ("search-api-limits", "2023-01-20", "The search API allows 60 requests per minute per key."),
    "rl_2025": ("search-api-limits", "2025-11-02", "The search API allows 300 requests per minute per key."),
    "auth_2026": ("auth", "2026-10-01", "API keys are rotated every 90 days."),
    "oncall_2024": ("oncall", "2024-02-01", "Search on-call: Priya, escalate to the infra channel."),
    "oncall_2026": ("oncall", "2026-11-20", "Search on-call: Marco, escalate to the search-oncall pager."),
    "rrf_2019": ("rrf-explainer", "2019-05-01", "RRF sums 1/(k + rank) across lists, k is usually 60."),
    "rrf_blog_2026": ("blog-hybrid", "2026-11-28", "We tried hybrid search this quarter and it felt better."),
    "chunk_2020": ("chunking", "2020-08-11", "Chunk size trades retrieval precision for context."),
}

# (query, retriever scores as they'd come back, gold). the scores are what a decent
# retriever does on near-identical versions: old ones often edge out the new ones
_QUERIES = [
    ("what is the current refund window?", {"refund_2021": 0.82, "refund_2024": 0.79, "refund_2026": 0.78, "ship_2026": 0.55}, "refund_2026"),
    ("latest rate limit for the search API", {"rl_2023": 0.88, "rl_2025": 0.84, "auth_2026": 0.60}, "rl_2025"),
    ("who is on call for search right now", {"oncall_2024": 0.80, "oncall_2026": 0.76}, "oncall_2026"),
    ("what was the refund window in 2021?", {"refund_2021": 0.84, "refund_2024": 0.80, "refund_2026": 0.79}, "refund_2021"),
    ("search API rate limits before 2024", {"rl_2023": 0.80, "rl_2025": 0.83, "auth_2026": 0.50}, "rl_2023"),
    ("how does reciprocal rank fusion work", {"rrf_2019": 0.90, "rrf_blog_2026": 0.70, "chunk_2020": 0.40}, "rrf_2019"),
]


def _results(scores: dict[str, float]) -> list[dict]:
    return [{"chunk_id": cid, "doc": _DOCS[cid][0], "metadata": {"updated_at": _DOCS[cid][1]},
             "text": _DOCS[cid][2], "score": s} for cid, s in scores.items()]


def demo() -> None:
    logging.getLogger("recency_rerank").setLevel(logging.WARNING)

    strategies = {
        "relevance only": lambda res, q: sorted(res, key=lambda r: -r["score"]),
        "always decay (w=0.5)": lambda res, q: rerank(res, q, _TODAY, recent_weight=0.5, neutral_weight=0.5,
                                                      out_of_range_penalty=1.0),
        "intent-aware": lambda res, q: rerank(res, q, _TODAY),
    }
    hits = {k: 0 for k in strategies}

    print(f"\n{'query':40s} {'intent':8s} " + " ".join(f"{k[:20]:>20s}" for k in strategies))
    for q, scores, gold in _QUERIES:
        intent = temporal_intent(q, _TODAY)
        row = []
        for name, fn in strategies.items():
            top = fn(_results(scores), q)[0]["chunk_id"]
            ok = top == gold
            hits[name] += ok
            row.append(f"{('ok ' if ok else 'XX ') + top:>20s}")
        print(f"{q:40s} {intent['mode']:8s} " + " ".join(row))

    n = len(_QUERIES)
    print(f"\n{'top-1 accuracy':40s} {'':8s} " + " ".join(f"{hits[k] / n:20.2f}" for k in strategies))

    # supersession: three versions of one policy in the prompt -> one
    q, scores, _ = _QUERIES[0]
    plain = rerank(_results(scores), q, _TODAY)
    sup = rerank(_results(scores), q, _TODAY, supersede_key="doc")
    refund_versions = lambda rs: sum(r["doc"] == "refund-policy" for r in rs)
    print(f"\nsupersede on '{q}': refund-policy versions in results {refund_versions(plain)} -> {refund_versions(sup)}")
    hist = rerank(_results(_QUERIES[3][1]), _QUERIES[3][0], _TODAY, supersede_key="doc")
    print(f"same key on the 2021 query (range, so skipped): top = {hist[0]['chunk_id']}")

    # self-checks
    assert hits["intent-aware"] == n, "intent-aware should get every demo query"
    assert hits["relevance only"] < n and hits["always decay (w=0.5)"] < n
    assert refund_versions(sup) == 1 and sup[0]["chunk_id"] == "refund_2026"
    assert hist[0]["chunk_id"] == "refund_2021"

    ti = lambda s: temporal_intent(s, _TODAY)
    assert ti("limits before 2024")["end"] == date(2023, 12, 31)
    assert ti("changes after 2023")["start"] == date(2024, 1, 1)
    assert ti("since 2023")["start"] == date(2023, 1, 1)
    r = ti("pricing between 2020 and 2022")
    assert (r["start"], r["end"]) == (date(2020, 1, 1), date(2022, 12, 31))
    assert ti("what changed last year")["end"] == date(2025, 12, 31)
    assert ti("is this still supported")["mode"] == "recent"
    assert ti("new york office address")["mode"] == "neutral"
    assert ti("latest pricing in 2022")["mode"] == "range" and ti("latest pricing in 2022")["recent"]

    assert parse_date("2024-06-01T10:00:00Z") == date(2024, 6, 1)
    assert parse_date("2024-06") == date(2024, 6, 1)
    assert parse_date(1717200000) == parse_date(1717200000000) == date(2024, 6, 1)
    assert parse_date("not a date") is None
    assert decay(None, _TODAY, 365) == MISSING_DATE_DECAY
    assert decay(date(2030, 1, 1), _TODAY, 365) == 1.0
    # negative logits from a cross-encoder still rank sanely
    logits = [{"chunk_id": "a", "score": -1.0, "date": "2026-11-01"}, {"chunk_id": "b", "score": 3.0, "date": "2026-11-01"}]
    assert rerank(logits, "how does x work", _TODAY)[0]["chunk_id"] == "b"
    print("\nself-checks passed")


def main():
    parser = argparse.ArgumentParser(description="Rescore retrieved chunks by relevance + query-aware recency")
    parser.add_argument("results", nargs="?", help="results JSON (list with score + a date field)")
    parser.add_argument("--query", help="the user query, needed to read time intent")
    parser.add_argument("--out", default="recency_reranked.json")
    parser.add_argument("--half-life", type=float, default=DEFAULT_HALF_LIFE_DAYS, help="days")
    parser.add_argument("--recent-weight", type=float, default=RECENT_WEIGHT)
    parser.add_argument("--neutral-weight", type=float, default=NEUTRAL_WEIGHT)
    parser.add_argument("--out-of-range-penalty", type=float, default=OUT_OF_RANGE_PENALTY)
    parser.add_argument("--supersede-key", help="field naming the same doc across versions, keeps the newest")
    parser.add_argument("--date-key", help=f"date field (default: first of {', '.join(DATE_KEYS)})")
    parser.add_argument("--score-key", default="score")
    parser.add_argument("--today", help="pretend today is this date (YYYY-MM-DD), for replaying old queries")
    parser.add_argument("--demo", action="store_true", help="offline demo + self-checks")
    args = parser.parse_args()

    if args.demo:
        demo()
        return
    if not (args.results and args.query):
        parser.error("need a results file and --query, or --demo")

    with open(args.results) as f:
        results = json.load(f)
    ranked = rerank(
        results, args.query,
        today=parse_date(args.today) if args.today else None,
        half_life_days=args.half_life,
        recent_weight=args.recent_weight,
        neutral_weight=args.neutral_weight,
        out_of_range_penalty=args.out_of_range_penalty,
        supersede_key=args.supersede_key,
        date_key=args.date_key,
        score_key=args.score_key,
    )
    with open(args.out, "w") as f:
        json.dump(ranked, f, indent=2, ensure_ascii=False)
    log.info(f"wrote {len(ranked)} results to {args.out}")


if __name__ == "__main__":
    main()
