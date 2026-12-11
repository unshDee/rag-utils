"""
Semantic answer cache: if someone already asked this, skip retrieval and generation.

Support and internal-docs traffic is very repetitive. "how do i reset my password" shows
up fifty ways a day and each one pays for embed + retrieve + rerank + an LLM call to get
the same answer. Embed the query, look for a cached query above a cosine threshold,
return its answer. That's GPTCache (Bang 2023, https://aclanthology.org/2023.nlposs-1.24/)
and it's ten lines. The other 300 lines here are for the ways it goes wrong:

  1. false hits. "refund window for the monthly plan" vs "refund window for the annual
     plan" sits at 0.95+ cosine on any embedder, higher than most real paraphrases. so
     no single threshold separates them: set it high enough to block those and you block
     the paraphrases too. a miss costs one LLM call, a false hit is a wrong answer served
     instantly with full confidence, and nobody sees it in the logs because nothing
     failed. MeanCache (Gill et al. 2024, https://arxiv.org/abs/2403.02694) and vCache
     (Schroeder et al., ICLR 2026, https://arxiv.org/abs/2502.03771) both start from this
     problem, vCache by learning a threshold per cached prompt. this does the cheap
     version: a lexical guard after the cosine check. numbers must match, negation must
     match, and the two queries can't each have a content word the other lacks (that's a
     swap: monthly/annual, staging/prod, ios/android).
  2. stale answers. the doc changed, the cache didn't. every entry keeps a hash of the
     chunks it was generated from, `invalidate_stale(chunks)` after a reindex drops the
     ones whose sources changed or disappeared. TTL is the backstop, not the mechanism.
  3. leaking across users. a cached answer was built from whatever the first asker was
     allowed to retrieve. `scope` (tenant, role, ACL hash) is part of the key, and there
     is no "search all scopes" option on purpose.

Don't cache answers that depend on who is asking or when ("my last invoice", "today's
on-call"). Nothing here detects that, keep those routes away from the cache.

The threshold doesn't transfer between embedders (0.9 on MiniLM is not 0.9 on
text-embedding-3). `--tune` takes labeled query pairs and prints hit rate and false-hit
rate per threshold, with and without the guard, so you pick it from data.

Lookup is a brute-force matrix product. fine to ~100k entries, past that put the query
vectors in whatever vector store you already run and keep the guard + invalidation.

Requires: numpy, sentence-transformers (optional, falls back to lexical hashing)

Usage:
    python semantic_cache.py --demo
    python semantic_cache.py --tune pairs.jsonl --model all-MiniLM-L6-v2
        # pairs.jsonl: {"a": "...", "b": "...", "same": true}  (same = one answer serves both)

    from semantic_cache import SemanticCache
    cache = SemanticCache(embedder=model.encode, threshold=0.9, ttl_seconds=86400)
    hit = cache.get(query, scope=tenant_id)
    if hit:
        answer = hit["answer"]
    else:
        answer = run_pipeline(query)                       # chunks = what went in the prompt
        cache.put(query, answer, sources=chunks, scope=tenant_id)
    cache.invalidate_stale(all_chunks)                     # after every reindex
"""

import re
import json
import time
import zlib
import hashlib
import logging
import argparse
from typing import Any, Callable

import numpy as np

log = logging.getLogger("semantic_cache")
logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")

# starting point for sentence-transformers style models. it does not transfer between
# embedders, run --tune on your own query pairs before trusting it
DEFAULT_THRESHOLD = 0.9

# a day. the source hashes do the real invalidation, this is for whatever they can't see
# (prompt changes, model upgrades, an answer that was just bad)
DEFAULT_TTL_SECONDS = 24 * 3600

# how many above-threshold candidates to try when the guard rejects the best one. the
# right entry is often second: "annual plan" is cached twice, once for refunds, once for
# pricing
MAX_CANDIDATES = 5

# short list on purpose. anything in here is ignored by the swap check, so a word that
# changes the answer must not be in it ("my", "all", "before", "after" are left out)
_STOP = set("a an the is are was were be do does did can could would should will i you we it "
            "to of for in on at with and or how what whats when where which who why "
            "please thanks hi hello me tell there this that s".split())
_NEG = re.compile(r"\b(no|not|never|without|cannot|except|non)\b|n't|\bun(?=supported|able|available)")


class HashingEmbedder:
    """dependency-free fallback: character n-gram hashing + L2 norm. lexical only, it's
    here so the demo and --tune run with no model download. crc32 instead of hash() so
    the numbers are the same on every run"""

    def __init__(self, dim: int = 1024, ngram: int = 3):
        self.dim, self.ngram = dim, ngram

    def __call__(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            t = f" {' '.join(_tokens(t))} "
            for j in range(len(t) - self.ngram + 1):
                out[i, zlib.crc32(t[j:j + self.ngram].encode()) % self.dim] += 1.0
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:[.,][0-9]+)*", text.lower().replace("’", "'").replace("n't", " not"))


def _stem(w: str) -> str:
    # crude, just enough that reset/resetting and invoice/invoices don't count as a swap
    for suf in ("ing", "ed", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            w = w[: -len(suf)]
            # resetting -> resett -> reset
            return w[:-1] if suf != "s" and w[-1] == w[-2] else w
    return w


def guard(a: str, b: str) -> str | None:
    """
    None if `b`'s cached answer can be served for `a`, else the reason it can't.

    deliberately one-sided: it only ever turns a hit into a miss. it will reject real
    paraphrases that swap a synonym ("reset" vs "change" my password), and that's the
    trade, a miss costs one pipeline run. one-sided extras ("refund window" vs "refund
    window please asap") pass, so a query that only *adds* a qualifier ("... for
    enterprise") is left to the cosine threshold. if that bites you, require equal
    content sets (drop the `and` below)
    """
    la, lb = a.lower().replace("’", "'"), b.lower().replace("’", "'")
    ta, tb = _tokens(a), _tokens(b)
    na, nb = sorted(t for t in ta if t[0].isdigit()), sorted(t for t in tb if t[0].isdigit())
    if na != nb:
        return f"numbers differ: {na} vs {nb}"
    if bool(_NEG.search(la)) != bool(_NEG.search(lb)):
        return "negation differs"
    ca = {_stem(t) for t in ta if t not in _STOP}
    cb = {_stem(t) for t in tb if t not in _STOP}
    if (ca - cb) and (cb - ca):
        return f"swapped terms: {sorted(ca - cb)} vs {sorted(cb - ca)}"
    return None


def _fingerprint(sources: list[dict] | dict[str, str] | None) -> dict[str, str]:
    """chunk_id -> short content hash, for the chunks an answer was generated from"""
    if not sources:
        return {}
    items = sources.items() if isinstance(sources, dict) else ((str(c["chunk_id"]), c.get("text", "")) for c in sources)
    return {cid: hashlib.md5(text.encode()).hexdigest()[:12] for cid, text in items}


class SemanticCache:
    def __init__(
        self,
        embedder: Callable[[list[str]], Any] | None = None,
        threshold: float = DEFAULT_THRESHOLD,
        ttl_seconds: float | None = DEFAULT_TTL_SECONDS,
        use_guard: bool = True,
    ):
        """embedder: callable(list[str]) -> (n, d) array, same one for put and get.
        doesn't have to be your retrieval embedder, a small fast one is fine here"""
        self.embedder = embedder or HashingEmbedder()
        self.threshold, self.ttl, self.use_guard = threshold, ttl_seconds, use_guard
        self.entries: list[dict[str, Any]] = []
        self._vecs = np.zeros((0, 0), dtype=np.float32)
        self.stats = {"hits": 0, "misses": 0, "guard_blocked": 0}

    def _embed(self, text: str) -> np.ndarray:
        v = np.asarray(self.embedder([text]), dtype=np.float32)[0]
        return v / max(float(np.linalg.norm(v)), 1e-9)

    def _drop(self, keep: list[bool]) -> int:
        n = len(keep) - sum(keep)
        if n:
            self.entries = [e for e, k in zip(self.entries, keep) if k]
            self._vecs = self._vecs[np.array(keep, dtype=bool)]
        return n

    def put(self, query: str, answer: str, sources: list[dict] | dict[str, str] | None = None,
            scope: str = "", now: float | None = None) -> None:
        """
        sources: the chunks that went into the prompt (dicts with chunk_id/text, or
        {chunk_id: text}). without them invalidate_stale can't touch this entry and
        you're on TTL alone. don't put() refusals or "I don't know" answers, you'd be
        caching the retrieval failure and serving it after the doc gets added
        """
        v = self._embed(query)
        self._vecs = v[None, :] if not len(self.entries) else np.vstack([self._vecs, v])
        self.entries.append({"query": query, "answer": answer, "scope": scope,
                             "sources": _fingerprint(sources), "created": now if now is not None else time.time()})

    def get(self, query: str, scope: str = "", now: float | None = None) -> dict[str, Any] | None:
        """-> the cached entry plus `similarity`, or None. expired entries are dropped on the way"""
        now = now if now is not None else time.time()
        if self.ttl is not None:
            self._drop([now - e["created"] <= self.ttl for e in self.entries])
        if not self.entries:
            self.stats["misses"] += 1
            return None

        sims = self._vecs @ self._embed(query)
        blocked = False
        tried = 0
        for i in np.argsort(-sims):
            if sims[i] < self.threshold or tried >= MAX_CANDIDATES:
                break
            e = self.entries[i]
            if e["scope"] != scope:
                continue  # not a candidate at all, doesn't use up a try
            tried += 1
            why = guard(query, e["query"]) if self.use_guard else None
            if why:
                blocked = True
                log.debug(f"guard blocked {query!r} ~ {e['query']!r} ({sims[i]:.3f}): {why}")
                continue
            self.stats["hits"] += 1
            return {**e, "similarity": float(sims[i])}
        self.stats["misses"] += 1
        self.stats["guard_blocked"] += blocked
        return None

    def invalidate(self, chunk_ids: list[str]) -> int:
        """drop every answer that used any of these chunks. for when you know what changed"""
        ids = set(map(str, chunk_ids))
        return self._drop([not (ids & e["sources"].keys()) for e in self.entries])

    def invalidate_stale(self, chunks: list[dict]) -> int:
        """
        drop answers whose source chunks changed or no longer exist. pass the whole
        current corpus (chunk_id/text), not a diff: a deleted chunk only shows up as
        missing. assumes chunk_ids are stable across reindexing, if yours are positional
        (doc#3) and the chunker shifts everything by one, this correctly drops the lot
        """
        current = _fingerprint(chunks)
        n = self._drop([all(current.get(cid) == h for cid, h in e["sources"].items()) for e in self.entries])
        if n:
            log.info(f"invalidate_stale: dropped {n} entries, {len(self.entries)} left")
        return n

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump({"entries": self.entries, "vecs": self._vecs.tolist()}, f)

    def load(self, path: str) -> None:
        """vectors are only valid for the embedder that wrote them, there's no check"""
        with open(path) as f:
            data = json.load(f)
        self.entries, self._vecs = data["entries"], np.array(data["vecs"], dtype=np.float32)


def tune(pairs: list[dict], embedder: Callable[[list[str]], Any],
         thresholds: list[float] | None = None) -> list[dict[str, float]]:
    """
    pairs: {"a", "b", "same"}. same=True means one cached answer serves both queries.
    per threshold: hit = share of same pairs that would hit, false = share of
    different pairs that would hit (wrong answer served), for cosine alone and with the guard.
    get the same=False pairs from real traffic: nearest neighbours in your query log
    that have different answers. random pairs are all easy and tell you nothing
    """
    a = np.asarray(embedder([p["a"] for p in pairs]), dtype=np.float32)
    b = np.asarray(embedder([p["b"] for p in pairs]), dtype=np.float32)
    sims = (a * b).sum(1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-9)
    ok = np.array([guard(p["a"], p["b"]) is None for p in pairs])
    same = np.array([bool(p["same"]) for p in pairs])
    if same.all() or not same.any():
        raise ValueError("need both same=true and same=false pairs")
    rows = []
    for t in thresholds or [round(x, 2) for x in np.arange(0.50, 0.99, 0.05)]:
        over = sims >= t
        rows.append({"threshold": t,
                     "hit": float(over[same].mean()), "false": float(over[~same].mean()),
                     "hit_guard": float((over & ok)[same].mean()), "false_guard": float((over & ok)[~same].mean())})
    return rows


def print_tune(rows: list[dict[str, float]]) -> None:
    print(f"\n  {'':9} {'cosine only':^17}   {'cosine + guard':^17}")
    print(f"  {'threshold':9} {'hit':>8} {'false':>8}   {'hit':>8} {'false':>8}")
    for r in rows:
        print(f"  {r['threshold']:<9.2f} {r['hit']:8.2f} {r['false']:8.2f}   {r['hit_guard']:8.2f} {r['false_guard']:8.2f}")
    for label, h, f in (("cosine only", "hit", "false"), ("cosine + guard", "hit_guard", "false_guard")):
        safe = [r for r in rows if r[f] == 0]
        best = max(safe, key=lambda r: r[h]) if safe else None
        print(f"\n  {label:14}: " + (f"best hit rate with zero false hits = {best[h]:.2f} at threshold {best['threshold']:.2f}"
                                     if best else "no threshold in range gets to zero false hits"))
    print()


# --- demo ---

# same = one answer is right for both
_PAIRS = [
    ("how do i reset my password", "how can I reset my password?", True),
    ("how do i reset my password", "resetting my password", True),
    ("what is the refund window for the annual plan", "refund window for annual plan?", True),
    ("where can i download my invoices", "where do I download invoices", True),
    ("is sso supported on the team plan", "does the team plan support sso", True),
    ("how to rotate an api key", "hi, how do i rotate api keys please", True),
    ("what is the rate limit for the search api", "search api rate limit", True),
    ("can i export my data to csv", "how do i export data to csv", True),
    ("how do i reset my password", "how do i change my password", True),   # synonym swap, the guard will miss this one
    ("how do i cancel my subscription", "what's the way to end my plan", True),  # nothing lexical in common
    # the ones that hurt: one word apart, different answer
    ("what is the refund window for the annual plan", "what is the refund window for the monthly plan", False),
    ("how do i deploy to staging", "how do i deploy to production", False),
    ("is sso supported on the team plan", "is sso supported on the free plan", False),
    ("what is the rate limit for the search api", "what is the rate limit for the ingest api", False),
    ("how do i enable two factor auth on ios", "how do i enable two factor auth on android", False),
    ("does the v2 api support batch requests", "does the v3 api support batch requests", False),
    ("can i export more than 10000 rows", "can i export more than 50000 rows", False),
    ("is the export endpoint supported in eu", "is the export endpoint not supported in eu", False),
    ("can i use the api without a key", "can i use the api with a key", False),
    ("how do i add a user to a workspace", "how do i remove a user from a workspace", False),
]


def demo() -> None:
    emb = HashingEmbedder()
    pairs = [{"a": a, "b": b, "same": s} for a, b, s in _PAIRS]
    n_same = sum(p["same"] for p in pairs)
    print(f"\n{n_same} paraphrase pairs, {len(pairs) - n_same} near-miss pairs (one word apart, different answer)")
    print("hashing embedder, so the absolute thresholds mean nothing outside this demo")
    rows = tune(pairs, emb)
    print_tune(rows)

    # best zero-false-hit hit rate per mode. cosine alone usually has none in range
    cos_hit = max((r["hit"] for r in rows if r["false"] == 0), default=0.0)
    grd = max((r for r in rows if r["false_guard"] == 0), key=lambda r: r["hit_guard"])
    assert grd["hit_guard"] > cos_hit, "guard should buy hit rate at zero false hits"
    assert all(r["false_guard"] == 0 for r in rows), "guard let a near-miss through"

    # the cache itself, at the threshold the table picked for the guard
    t0 = 1_000_000.0
    cache = SemanticCache(emb, threshold=grd["threshold"], ttl_seconds=3600)
    chunks = [{"chunk_id": "refunds#2", "text": "Annual plans can be refunded within 30 days."},
              {"chunk_id": "auth#1", "text": "Reset your password from Settings > Security."}]
    cache.put("what is the refund window for the annual plan", "30 days.", sources=[chunks[0]], scope="acme", now=t0)
    cache.put("how do i reset my password", "Settings > Security.", sources=[chunks[1]], scope="acme", now=t0)

    hit = cache.get("refund window for annual plan?", scope="acme", now=t0 + 60)
    assert hit and hit["answer"] == "30 days."
    print(f"paraphrase         -> hit ({hit['similarity']:.2f}): {hit['answer']!r}")

    near = "what is the refund window for the monthly plan"
    naive = SemanticCache(emb, threshold=grd["threshold"], use_guard=False)
    naive.put("what is the refund window for the annual plan", "30 days.", now=t0)
    wrong = naive.get(near, now=t0)
    assert wrong and cache.get(near, scope="acme", now=t0 + 60) is None
    print(f"monthly vs annual  -> no guard: hit ({wrong['similarity']:.2f}), serves {wrong['answer']!r}. with guard: miss")

    assert cache.get("how do i reset my password", scope="globex", now=t0 + 60) is None
    print("same query, other tenant -> miss")

    chunks[0]["text"] = "Annual plans can be refunded within 14 days."
    assert cache.invalidate_stale(chunks) == 1
    assert cache.get("refund window for annual plan?", scope="acme", now=t0 + 60) is None
    assert cache.get("how do i reset my password", scope="acme", now=t0 + 60) is not None
    print("refund chunk edited -> refund answer dropped, password answer kept")

    assert cache.get("how do i reset my password", scope="acme", now=t0 + 7200) is None and not cache.entries
    print("2h later, ttl 1h    -> expired")

    assert guard("export 10000 rows", "export 10,000 rows") is not None  # strict on purpose, numbers aren't normalized
    assert guard("is it supported", "isn't it supported") == "negation differs"
    assert guard("reset my password", "please reset my password thanks") is None
    assert guard("download invoices", "downloading my invoice") is None
    assert cache.invalidate(["nope"]) == 0
    print(f"\nstats: {cache.stats}")
    print("self-checks passed")


def main():
    parser = argparse.ArgumentParser(description="Semantic answer cache with a false-hit guard and source invalidation")
    parser.add_argument("--demo", action="store_true", help="offline demo + self-checks")
    parser.add_argument("--tune", metavar="PAIRS_JSONL", help='labeled pairs, one {"a", "b", "same"} per line')
    parser.add_argument("--model", help="sentence-transformers model (default: hashing fallback)")
    parser.add_argument("--thresholds", type=float, nargs="+", help="thresholds to try (default 0.50 to 0.95)")
    args = parser.parse_args()

    if args.demo:
        demo()
    elif args.tune:
        if args.model:
            from sentence_transformers import SentenceTransformer
            embedder = SentenceTransformer(args.model).encode
        else:
            log.warning("No --model given, using the hashing fallback. tune with the embedder you'll deploy")
            embedder = HashingEmbedder()
        with open(args.tune) as f:
            pairs = [json.loads(line) for line in f if line.strip()]
        log.info(f"{len(pairs)} pairs from {args.tune}")
        print_tune(tune(pairs, embedder, args.thresholds))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
