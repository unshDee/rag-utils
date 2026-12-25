"""
Turn the constraints in a question into metadata filters, and check them before they
touch the index.

"what does Atlas cost in the EU" has two parts: a topic (cost) and two hard constraints
(product, region). Embeddings only do the topic. If the chunk says "the pro plan is $40
per seat" and the product name only lives in its metadata, every product's pricing chunk
scores the same and you get a coin flip. The fix is known as self-query retrieval: an LLM
reads the question and writes the filter. Multi-Meta-RAG (Poliakov & Shvai 2024,
https://arxiv.org/abs/2406.13213) does it for source and date on multi-hop questions,
HyST (https://arxiv.org/abs/2508.18048) for semi-structured tables.

The catch is that a wrong filter is worse than no filter. Bad ranking still leaves the
answer at rank 8, a bad filter removes it and nothing in the logs looks broken. So the
model's output is treated as a guess and goes through three steps:

  catalog  : fields, types and real values are read from your chunks, so the model picks
             from what's actually in the index instead of guessing a schema
  validate : unknown fields are dropped, values are resolved to the stored spelling
             ("atlas" -> "Atlas", "Kobalt" -> "Cobalt"), "2023" becomes a proper date
             range, and every condition has to quote the words in the question it came
             from. no quote, no filter. that kills the "helpful" year nobody asked for
  relax    : if nothing matches, drop the least certain condition and try again, and
             report which one went so the answer can say "nothing for 2026, but..."

Chunks that don't have the field at all pass the filter by default. The company-wide
refund policy has no `product`, and a plain product filter would hide it for everyone.

Backends:
  llm   : one Haiku call with structured output, handles paraphrase and relative dates
  rules : exact mentions of known values plus "since/before/in 2024". free, no API, and
          enough when users type product names the way you store them

Two things to get right when you wire it in. Apply the filter inside the vector search,
not on the top-k afterwards, or you filter 5 results down to 0. And never use this for
tenant or permission filters: those come from the session, not from what the user typed.

Requires: stdlib only (rules), anthropic + ANTHROPIC_API_KEY (llm)

Usage:
    python self_query_filter.py --demo
    python self_query_filter.py chunks.json --show-catalog
    python self_query_filter.py chunks.json --query "Atlas pricing in the EU since 2024" --out filtered.json
    python self_query_filter.py chunks.json --query "..." --backend rules --aliases aliases.json --qdrant

    from self_query_filter import build_catalog, extract_llm, validate, relax, to_qdrant
    catalog = build_catalog(chunks)                       # once per index build
    conds, dropped = validate(extract_llm(query, catalog), catalog, query)
    conds, relaxed = relax(conds, count_fn=lambda c: client.count(
        "docs", count_filter=models.Filter(**to_qdrant(c, keep_missing=False))).count)
    # then search with query_filter=models.Filter(**to_qdrant(conds))
"""

import os
import re
import json
import random
import logging
import argparse
from collections import Counter
from datetime import date, timedelta
from difflib import SequenceMatcher
from typing import Any, Callable

log = logging.getLogger("self_query_filter")
logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")

# one short extraction per query and it sits in front of retrieval, so latency matters
# more than smarts here
DEFAULT_MODEL = "claude-haiku-5-5"

# more distinct values than this and it's an id, a title or a url, not something people
# filter by. it would also bloat the prompt
MAX_ENUM_VALUES = 50

# typo tolerance when resolving a value. 0.8 lets "Kobalt" find "Cobalt". digits have to
# match exactly whatever the ratio is, "v2.1" and "v2.2" are not typos of each other
FUZZY_CUTOFF = 0.8

# relax only when the filter matches nothing. two matching chunks is often the right
# answer, don't dilute it because it looks small
MIN_RESULTS = 1

# share of values that must look like dates/numbers for the field to count as one. below
# 1.0 so a single "TBD" doesn't turn updated_at into a string field
TYPE_MAJORITY = 0.95

NOT_FILTERABLE = {"text", "chunk_id", "id", "score", "embedding", "vector", "context"}
OPS = ("eq", "ne", "gt", "gte", "lt", "lte")


# --- catalog ---------------------------------------------------------------------

def norm(s: Any) -> str:
    return " ".join(re.findall(r"\w+", str(s).casefold()))


def period(v: Any) -> tuple[date, date] | None:
    """'2023' / '2023-06' / '2023-06-14' -> [start, next start). a full date is a 1-day period"""
    m = re.match(r"^\s*(\d{4})(?:-(\d{1,2})(?:-(\d{1,2}))?)?(?:[T ].*)?\s*$", str(v))
    if not m:
        return None
    y, mo, d = (int(x) if x else None for x in m.groups())
    try:
        if d:
            start = date(y, mo, d)
            return start, start + timedelta(days=1)
        if mo:
            return date(y, mo, 1), date(y + mo // 12, mo % 12 + 1, 1)
        return date(y, 1, 1), date(y + 1, 1, 1)
    except (ValueError, OverflowError):
        return None


def get_values(chunk: dict, field: str) -> list:
    """always a list, so scalar and list-valued metadata (tags) go down one path"""
    v = (chunk.get("metadata") or {}).get(field, chunk.get(field))
    vals = v if isinstance(v, list) else [v]
    return [x for x in vals if x is not None and x != ""]


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def build_catalog(chunks: list[dict], fields: list[str] | None = None) -> dict[str, dict]:
    """
    -> {field: {"kind": enum|number|date, "values": {normalized: [stored spellings]}, "min", "max", "coverage"}}

    rebuild it with the index. a stale catalog drops filters on values that were added since
    """
    names = fields or sorted({k for c in chunks for k in (*c, *(c.get("metadata") or {}))
                              if k not in NOT_FILTERABLE and k != "metadata" and not k.startswith("_")})
    catalog = {}
    for f in names:
        per_chunk = [vs for c in chunks if (vs := get_values(c, f))]
        vals = [v for vs in per_chunk for v in vs]
        if not vals or any(isinstance(v, (dict, list)) for v in vals):
            continue
        info: dict[str, Any] = {"coverage": round(len(per_chunk) / len(chunks), 3)}
        need = TYPE_MAJORITY * len(vals)
        nums = [v for v in vals if _is_num(v)]
        # full dates only: a bare "2023" string is as likely to be a version or a label
        dates = [p[0] for v in vals if isinstance(v, str) and "-" in v and (p := period(v))]
        if len(nums) >= need:
            info |= {"kind": "number", "min": min(nums), "max": max(nums)}
        elif len(dates) >= need:
            info |= {"kind": "date", "min": min(dates).isoformat(), "max": max(dates).isoformat()}
        else:
            values: dict[str, list] = {}
            for v in vals:
                if v not in values.setdefault(norm(v), []):
                    values[norm(v)].append(v)  # "Billing" and "billing" are one value, keep both spellings
            if not fields and (len(values) > MAX_ENUM_VALUES or len(values) > max(1, len(per_chunk) / 2)):
                log.debug(f"skipping '{f}': {len(values)} distinct values, looks like an id or free text")
                continue
            info |= {"kind": "enum", "values": values}
        catalog[f] = info
    return catalog


def describe(catalog: dict[str, dict]) -> str:
    lines = []
    for f, i in catalog.items():
        what = ("one of " + json.dumps([v[0] for v in i["values"].values()], ensure_ascii=False)
                if i["kind"] == "enum" else f"{i['min']} to {i['max']}")
        lines.append(f"- {f} ({i['kind']}): {what}")
    return "\n".join(lines)


# --- extraction: both backends return raw [{"field", "op", "value", "evidence"}] ---

def extract_llm(query: str, catalog: dict[str, dict], model: str = DEFAULT_MODEL,
                today: date | None = None, client=None) -> list[dict[str, str]]:
    if not catalog:
        return []
    if client is None:
        try:
            import anthropic
        except ImportError:
            raise ImportError("pip install anthropic")
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise ValueError("ANTHROPIC_API_KEY not set in environment")
        client = anthropic.Anthropic()

    schema = {
        "type": "object", "additionalProperties": False, "required": ["conditions"],
        "properties": {"conditions": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "required": ["field", "op", "value", "evidence"],
            "properties": {
                "field": {"type": "string", "enum": list(catalog)},
                "op": {"type": "string", "enum": list(OPS)},
                "value": {"type": "string"},
                "evidence": {"type": "string"},
            }}}},
    }
    prompt = (
        "Extract metadata filters from a search query. Only extract constraints the user "
        "actually stated. Most queries have none or one, and an empty list is a normal answer: "
        "a missing filter costs a little ranking quality, a wrong one hides the answer.\n\n"
        f"Today is {(today or date.today()).isoformat()}.\n\nFields:\n{describe(catalog)}\n\n"
        "Rules:\n"
        "- evidence: the exact words copied from the query that state this constraint\n"
        "- value: for listed fields, the listed value the user means. If none fits, copy the "
        "user's own word instead of picking the closest one\n"
        "- dates: YYYY, YYYY-MM or YYYY-MM-DD. \"in 2023\" is one eq condition with value 2023\n"
        "- several values for one field (\"A and B\"): one eq condition per value\n"
        "- a word that is the topic of the question is not a filter\n\n"
        f"Query: {query}"
    )
    try:
        resp = client.messages.create(
            model=model,
            max_tokens=4000,  # thinking counts against this too
            output_config={"effort": "low", "format": {"type": "json_schema", "schema": schema}},
            messages=[{"role": "user", "content": prompt}],
        )
        if resp.stop_reason != "end_turn":
            raise ValueError(f"no usable output, stop_reason={resp.stop_reason}")
        return json.loads("".join(b.text for b in resp.content if b.type == "text"))["conditions"]
    except Exception as e:
        # fail open: unfiltered search is what you had before, an error page isn't
        log.warning(f"Filter extraction failed ({e}), searching without filters")
        return []


_NEGATED = re.compile(r"\b(?:not|except(?: for)?|excluding|without|other than)\s+(?:in\s+|for\s+)?(?:the\s+)?$", re.I)
_YEAR = r"((?:19|20)\d\d(?:-\d\d(?:-\d\d)?)?)\b"
_TIME = [(rf"\b(?:since|from)\s+{_YEAR}", "gte"), (rf"\bafter\s+{_YEAR}", "gt"),
         (rf"\bbefore\s+{_YEAR}", "lt"), (rf"\b(?:until|through|up to)\s+{_YEAR}", "lte"),
         (rf"\b(?:in|during|for)\s+{_YEAR}", "eq")]


def extract_rules(query: str, catalog: dict[str, dict], aliases: dict[str, dict] | None = None) -> list[dict[str, str]]:
    """
    literal mentions only. watch out for values that are everyday words: with
    status = open|closed, "how do I open a ticket" filters on status. leave such fields
    out with --fields, or use the llm backend
    """
    out = []
    for f, info in catalog.items():
        if info["kind"] != "enum":
            continue
        surfaces = {str(v) for vs in info["values"].values() for v in vs} | set((aliases or {}).get(f, {}))
        for s in surfaces:
            # short codes need to be uppercase in the query, else "contact us" means region=us
            pat, flags = (re.escape(s.upper()), 0) if len(s) <= 3 else (re.escape(s), re.I)
            if m := re.search(rf"(?<!\w){pat}(?!\w)", query, flags):
                op = "ne" if _NEGATED.search(query[:m.start()]) else "eq"
                out.append({"field": f, "op": op, "value": s, "evidence": m.group(0)})

    # with two date fields (created, updated) there's no telling which one is meant, so skip
    time_fields = [f for f, i in catalog.items() if i["kind"] == "date" or (i["kind"] == "number" and norm(f) == "year")]
    if len(time_fields) == 1:
        for pat, op in _TIME:
            for m in re.finditer(pat, query, re.I):
                out.append({"field": time_fields[0], "op": op, "value": m.group(1), "evidence": m.group(0)})
    return out


# --- validation ------------------------------------------------------------------

def resolve(value: Any, field: str, info: dict, aliases: dict[str, dict] | None = None) -> tuple[list, float]:
    """-> (stored spellings, confidence), or ([], 0) if it isn't something the index has"""
    v = norm(value)
    values = info["values"]
    if v in values:
        return values[v], 1.0
    alias = {norm(a): norm(t) for a, t in (aliases or {}).get(field, {}).items()}.get(v)
    if alias in values:
        return values[alias], 1.0
    digits = re.findall(r"\d+", v)
    scored = sorted(((SequenceMatcher(None, v, k).ratio(), k) for k in values
                     if re.findall(r"\d+", k) == digits), reverse=True)
    # a tie means we'd be guessing between two real values
    if scored and scored[0][0] >= FUZZY_CUTOFF and (len(scored) == 1 or scored[0][0] - scored[1][0] > 0.05):
        return values[scored[0][1]], round(scored[0][0], 3)
    return [], 0.0


def _range(kind: str, op: str, value: Any) -> dict | None:
    if kind == "date":
        # "after 2023" starts in 2024 and "through 2023" includes december. comparing the
        # raw string "2023" gets both of those wrong
        if not (p := period(value)):
            return None
        start, nxt = (d.isoformat() for d in p)
        return {"eq": {"gte": start, "lt": nxt}, "gte": {"gte": start}, "gt": {"gte": nxt},
                "lt": {"lt": start}, "lte": {"lt": nxt}}.get(op)
    try:
        n = float(str(value).replace(",", "").lstrip("$"))
    except ValueError:
        return None
    return {"gte": n, "lte": n} if op == "eq" else {op: n} if op != "ne" else None


def validate(raw: list[dict], catalog: dict[str, dict], query: str,
             aliases: dict[str, dict] | None = None) -> tuple[list[dict], list[dict]]:
    """
    -> (conditions, dropped). conditions are one per field and op:
         {"field", "op": "in"|"nin", "values": [...], "confidence"}
         {"field", "op": "range", "gte"/"gt"/"lt"/"lte": ..., "confidence"}
    dropped are the raw ones plus a "reason". log these, they show you missing aliases
    """
    dropped, groups = [], {}
    q = f" {norm(query)} "
    for c in raw:
        info = catalog.get(c.get("field"))
        ev = norm(c.get("evidence") or "")
        if info is None:
            dropped.append({**c, "reason": "unknown field"})
        elif c.get("op") not in OPS or (info["kind"] == "enum" and c["op"] not in ("eq", "ne")):
            dropped.append({**c, "reason": f"bad op for {info['kind']}"})
        elif not ev or f" {ev} " not in q:
            dropped.append({**c, "reason": "no evidence in the query"})
        else:
            groups.setdefault((c["field"], c["op"]), []).append(c)

    conds, ranges = [], {}
    for (f, op), cs in groups.items():
        if catalog[f]["kind"] == "enum":
            hits = [resolve(c["value"], f, catalog[f], aliases) for c in cs]
            misses = [{**c, "reason": "value not in the index"} for c, h in zip(cs, hits) if not h[0]]
            dropped += misses
            if misses and op == "eq":
                # "compare Atlas and Zephyr" with only Atlas known: filtering on Atlas alone
                # would hide whatever untagged text there is about Zephyr. all or nothing
                dropped += [{**c, "reason": "sibling value not in the index"} for c, h in zip(cs, hits) if h[0]]
                continue
            hits = [h for h in hits if h[0]]
            if hits:
                # A and B on one field means either, a chunk is rarely both
                conds.append({"field": f, "op": "in" if op == "eq" else "nin",
                              "values": list(dict.fromkeys(v for vs, _ in hits for v in vs)),
                              "confidence": min(conf for _, conf in hits)})
            continue

        parsed = []
        for c in cs:
            r = _range(catalog[f]["kind"], op, c["value"])
            if r:
                parsed.append(r)
            else:
                dropped.append({**c, "reason": f"can't use as {catalog[f]['kind']}"})
        if not parsed:
            continue
        if op == "eq":  # "2022 and 2023" is one span, intersecting them would match nothing
            parsed = [{k: (min if k == "gte" else max)(r[k] for r in parsed) for k in parsed[0]}]
        merged = ranges.setdefault(f, {"field": f, "op": "range", "confidence": 1.0})
        for r in parsed:
            for k, v in r.items():
                merged[k] = v if k not in merged else (max if k in ("gte", "gt") else min)(merged[k], v)
    return conds + list(ranges.values()), dropped


# --- applying --------------------------------------------------------------------

def matches(chunk: dict, conds: list[dict], keep_missing: bool = True) -> bool:
    for c in conds:
        vals = get_values(chunk, c["field"])
        if c["op"] == "range":
            is_date = any(isinstance(c.get(k), str) for k in ("gte", "lt"))
            # unparseable dates count as missing, same as no date at all
            vals = ([p[0].isoformat() for v in vals if (p := period(v))] if is_date
                    else [v for v in vals if _is_num(v)])
        if not vals:
            if keep_missing:
                continue
            return False
        if c["op"] == "in":
            ok = any(v in c["values"] for v in vals)
        elif c["op"] == "nin":
            ok = not any(v in c["values"] for v in vals)
        else:
            ok = any(("gte" not in c or v >= c["gte"]) and ("gt" not in c or v > c["gt"]) and
                     ("lt" not in c or v < c["lt"]) and ("lte" not in c or v <= c["lte"]) for v in vals)
        if not ok:
            return False
    return True


def relax(conds: list[dict], count_fn: Callable[[list[dict]], int],
          min_results: int = MIN_RESULTS) -> tuple[list[dict], list[dict]]:
    """
    drop conditions until at least min_results chunks match -> (kept, relaxed).
    count_fn is a count query against your DB, one extra call when the filter is fine. count
    with keep_missing=False: untagged chunks pass every filter, so with them included the
    count never hits zero and this never fires.

    tell the generator what was relaxed. otherwise it gets 2025 docs for a 2026 question
    and answers as if they were 2026
    """
    kept, relaxed = list(conds), []
    while kept and count_fn(kept) < min_results:
        # least certain first (fuzzy matches), then whichever one frees up results. fewest
        # results wins among those that work, it's the smallest step away from the question
        def cost(i: int) -> tuple:
            n = count_fn(kept[:i] + kept[i + 1:])
            return kept[i]["confidence"], n < min_results, n
        relaxed.append(kept.pop(min(range(len(kept)), key=cost)))
    if relaxed:
        log.info(f"relaxed: {[c['field'] for c in relaxed]}")
    return kept, relaxed


def to_qdrant(conds: list[dict], prefix: str = "metadata.", keep_missing: bool = True) -> dict:
    """
    qdrant filter as plain JSON, for the REST API or models.Filter(**f). for another DB copy
    this one, `matches` is the reference for what it should do. set prefix="" for flat payloads
    """
    must, must_not = [], []
    for c in conds:
        key = prefix + c["field"]
        empty = {"is_empty": {"key": key}}
        if c["op"] == "range":
            cond = {"key": key, "range": {k: c[k] + "T00:00:00Z" if isinstance(c[k], str) else c[k]
                                          for k in ("gte", "gt", "lt", "lte") if k in c}}
        else:
            # match.any doesn't take bools, so one match.value per value
            cond = {"should": [{"key": key, "match": {"value": v}} for v in c["values"]]}
        if c["op"] == "nin":
            must_not.append(cond)
            if not keep_missing:
                must_not.append(empty)
        else:
            must.append({"should": [cond, empty]} if keep_missing else cond)
    return {k: v for k, v in (("must", must), ("must_not", must_not)) if v}


# --- demo ------------------------------------------------------------------------

_ALIASES = {"region": {"europe": "eu"}}


def _demo_corpus() -> list[dict]:
    """same sentence for every product/region/year, the difference is only in metadata.
    that's what chunks look like once they're cut away from their title page"""
    texts = {"pricing": "What the pro plan will cost: ${n} per seat, billed yearly.",
             "limits": "Rate limits are {n} requests per minute per key.",
             "security": "Security certifications held: SOC 2 and ISO 27001, audit {n}."}
    chunks, n = [], 20
    for p in ("Atlas", "Borealis", "Cobalt"):
        for r in ("eu", "us", "apac"):
            for y in (2023, 2024, 2025):
                for t, text in texts.items():
                    n += 1
                    chunks.append({"chunk_id": f"{p}-{r}-{y}-{t}", "text": text.format(n=n),
                                   "metadata": {"product": p, "region": r, "updated_at": f"{y}-06-15"}})
    chunks.append({"chunk_id": "refunds", "text": "Refunds work the same for all products: 30 days, no questions.",
                   "metadata": {"updated_at": "2024-02-01"}})
    chunks.append({"chunk_id": "about", "text": "We are a small team and we like coffee."})  # no metadata at all
    random.Random(0).shuffle(chunks)  # so ties in the scorer don't follow the loop order
    return chunks


def _c(field: str, op: str, value: str, evidence: str) -> dict:
    return {"field": field, "op": op, "value": value, "evidence": evidence}


# (query, what the model returned, gold chunk ids). the model outputs are written by hand
# to cover the ways this goes wrong, they're not a measurement of any model
_CASES = [
    ("what does Atlas cost in the EU in 2025?",
     [_c("product", "eq", "atlas", "Atlas"), _c("region", "eq", "EU", "EU"), _c("updated_at", "eq", "2025", "in 2025")],
     ["Atlas-eu-2025-pricing"]),
    ("Borealis rate limits in APAC after 2024",
     [_c("product", "eq", "Borealis", "Borealis"), _c("region", "eq", "apac", "APAC"), _c("updated_at", "gt", "2024", "after 2024")],
     ["Borealis-apac-2025-limits"]),
    ("Cobalt security certifications in the US",  # nobody said 2025
     [_c("product", "eq", "Cobalt", "Cobalt"), _c("region", "eq", "us", "US"), _c("updated_at", "eq", "2025", "")],
     ["Cobalt-us-2023-security", "Cobalt-us-2024-security", "Cobalt-us-2025-security"]),
    ("Kobalt rate limits in the US in 2023",
     [_c("product", "eq", "Kobalt", "Kobalt"), _c("region", "eq", "us", "US"), _c("updated_at", "eq", "2023", "in 2023")],
     ["Cobalt-us-2023-limits"]),
    ("compare Atlas and Cobalt rate limits in the EU in 2024",
     [_c("product", "eq", "Atlas", "Atlas"), _c("product", "eq", "Cobalt", "Cobalt"),
      _c("region", "eq", "eu", "EU"), _c("updated_at", "eq", "2024", "in 2024")],
     ["Atlas-eu-2024-limits", "Cobalt-eu-2024-limits"]),
    ("Borealis cost in Europe before 2024, for the finance department",
     [_c("product", "eq", "Borealis", "Borealis"), _c("region", "eq", "Europe", "Europe"),
      _c("updated_at", "lt", "2024", "before 2024"), _c("department", "eq", "finance", "finance department")],
     ["Borealis-eu-2023-pricing"]),
    ("how do refunds work for Cobalt?",  # the answer has no product field
     [_c("product", "eq", "Cobalt", "Cobalt")], ["refunds"]),
    ("Atlas rate limits in APAC in 2026",  # doesn't exist, the older ones are the best we have
     [_c("product", "eq", "Atlas", "Atlas"), _c("region", "eq", "apac", "APAC"), _c("updated_at", "eq", "2026", "in 2026")],
     ["Atlas-apac-2023-limits", "Atlas-apac-2024-limits", "Atlas-apac-2025-limits"]),
]


def _search(query: str, chunks: list[dict], k: int = 3) -> list[dict]:
    """word overlap, stand-in for a real retriever"""
    q = set(norm(query).split())
    return sorted(chunks, key=lambda c: -len(q & set(norm(c["text"]).split())))[:k]


def _raw_match(chunk: dict, raw: list[dict]) -> bool:
    """what you get by passing the model's conditions to the DB as they are"""
    cmp = {"eq": lambda a, b: a == b, "ne": lambda a, b: a != b, "gt": lambda a, b: a > b,
           "gte": lambda a, b: a >= b, "lt": lambda a, b: a < b, "lte": lambda a, b: a <= b}
    return all(any(cmp[c["op"]](str(v), c["value"]) for v in get_values(chunk, c["field"])) for c in raw)


def demo() -> None:
    log.setLevel(logging.WARNING)
    chunks = _demo_corpus()
    catalog = build_catalog(chunks)
    print(f"\ncatalog from {len(chunks)} chunks:\n{describe(catalog)}\n")

    def count(cs: list[dict]) -> int:
        return sum(matches(c, cs, keep_missing=False) for c in chunks)

    recalls: dict[str, list[float]] = {}
    empty: Counter = Counter()
    for query, raw, gold in _CASES:
        valid, dropped = validate(raw, catalog, query, _ALIASES)
        kept, relaxed = relax(valid, count)
        ruled, _ = relax(validate(extract_rules(query, catalog, _ALIASES), catalog, query, _ALIASES)[0], count)
        runs = {
            "no filter": _search(query, chunks),
            "raw model filter": _search(query, [c for c in chunks if _raw_match(c, raw)]),
            "validated, on top-3 after": [c for c in _search(query, chunks) if matches(c, kept)],
            "validated": _search(query, [c for c in chunks if matches(c, valid)]),
            "validated + relaxed": _search(query, [c for c in chunks if matches(c, kept)]),
            "rules backend, same steps": _search(query, [c for c in chunks if matches(c, ruled)]),
        }
        for name, res in runs.items():
            recalls.setdefault(name, []).append(len({c["chunk_id"] for c in res} & set(gold)) / len(gold))
            empty[name] += not res
        print(query)
        for d in dropped:
            print(f"    dropped {d['field']}={d['value']!r}: {d['reason']}")
        for r in relaxed:
            print(f"    relaxed {r['field']}: nothing matched with it")
        print(f"    {len(chunks)} -> {sum(matches(c, kept) for c in chunks)} chunks to search")

    mean = {k: sum(v) / len(v) for k, v in recalls.items()}
    print(f"\n{'':28s} {'recall@3':>8s} {'empty results':>14s}")
    for name, m in mean.items():
        print(f"{name:28s} {m:8.2f} {empty[name]:11d}/{len(_CASES)}")

    # self-checks
    assert mean["validated + relaxed"] == 1.0 and empty["validated + relaxed"] == 0
    assert mean["raw model filter"] < mean["validated"] < 1.0 and mean["no filter"] < 0.5
    assert period("2023-12") == (date(2023, 12, 1), date(2024, 1, 1)) and period("2023-13") is None

    def v(raw: list[dict], q: str) -> list[dict]:
        return validate(raw, catalog, q, _ALIASES)[0]

    assert v([_c("updated_at", "lte", "2023", "through 2023")], "docs through 2023")[0]["lt"] == "2024-01-01"
    span = v([_c("updated_at", "eq", y, y) for y in ("2023", "2024")], "2023 and 2024 docs")[0]
    assert (span["gte"], span["lt"]) == ("2023-01-01", "2025-01-01")
    assert v([_c("product", "eq", "Atlas", "Atlas"), _c("product", "eq", "Zephyr", "Zephyr")], "Atlas vs Zephyr") == []
    versions = build_catalog([{"metadata": {"v": x}} for x in ("v2.1", "v2.2") * 3])["v"]
    assert resolve("V2.1", "v", versions)[0] == ["v2.1"] and resolve("v2.3", "v", versions)[0] == []
    assert extract_rules("contact us about Atlas", catalog) == [_c("product", "eq", "Atlas", "Atlas")]
    assert v(extract_rules("pricing except the US", catalog), "pricing except the US")[0]["op"] == "nin"
    assert validate([], catalog, "how do refunds work") == ([], [])
    print("\nself-checks passed")


def main():
    parser = argparse.ArgumentParser(description="Extract, validate and apply metadata filters from a query")
    parser.add_argument("chunks", nargs="?", help="chunks JSON, fields under `metadata` or top level")
    parser.add_argument("--query", help="the user query")
    parser.add_argument("--out", default="filtered.json")
    parser.add_argument("--backend", choices=["llm", "rules"], default="llm")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--fields", nargs="+", help="only filter on these (default: whatever looks filterable)")
    parser.add_argument("--aliases", help='JSON, {"region": {"europe": "eu"}}')
    parser.add_argument("--min-results", type=int, default=MIN_RESULTS, help="relax below this many matches")
    parser.add_argument("--strict-missing", action="store_true", help="drop chunks that don't have the field")
    parser.add_argument("--show-catalog", action="store_true", help="print the inferred fields and exit")
    parser.add_argument("--qdrant", action="store_true", help="also print the filter as qdrant JSON")
    parser.add_argument("--demo", action="store_true", help="offline demo + self-checks")
    args = parser.parse_args()

    if args.demo:
        demo()
        return
    if not (args.chunks and (args.query or args.show_catalog)):
        parser.error("need a chunks file and --query (or --show-catalog), or --demo")

    with open(args.chunks) as f:
        chunks = json.load(f)
    catalog = build_catalog(chunks, args.fields)
    if args.show_catalog:
        print(describe(catalog) or "no filterable fields found")
        return
    aliases = None
    if args.aliases:
        with open(args.aliases) as f:
            aliases = json.load(f)

    raw = (extract_llm(args.query, catalog, args.model) if args.backend == "llm"
           else extract_rules(args.query, catalog, aliases))
    conds, dropped = validate(raw, catalog, args.query, aliases)
    keep_missing = not args.strict_missing
    kept, relaxed = relax(conds, lambda cs: sum(matches(c, cs, keep_missing=False) for c in chunks), args.min_results)
    print(json.dumps({"filter": kept, "dropped": dropped, "relaxed": relaxed}, indent=2, ensure_ascii=False))
    if args.qdrant:
        print(json.dumps(to_qdrant(kept, keep_missing=keep_missing), indent=2, ensure_ascii=False))

    out = [c for c in chunks if matches(c, kept, keep_missing)]
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    log.info(f"{len(chunks)} -> {len(out)} chunks, wrote {args.out}")


if __name__ == "__main__":
    main()
