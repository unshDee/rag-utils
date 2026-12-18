"""
Incremental index sync: diff new chunks against what's indexed, touch only what changed.

Two ways a reindex usually goes wrong. You upsert everything and never delete, so the doc
someone removed in March is still being retrieved in December (nothing errors, it just
keeps ranking). Or you drop the collection and rebuild, which is correct but pays to
embed the whole corpus because one paragraph moved.

This keeps a small manifest of what's in the index (chunk_id -> hashes) and turns a fresh
chunks JSON into a plan:

  - embed    : text the index has never seen, the only part that costs money
  - reuse    : same text under a different chunk_id, copy the old vector over
  - metadata : same text, other fields changed, payload update only
  - delete   : chunk_id is gone from the source

"reuse" is the bit that actually matters. Most chunkers number chunks by position
(doc#0, doc#1, ...), so one new paragraph at the top shifts every id below it and a diff
keyed on chunk_id re-embeds the rest of the doc for nothing.

Same family as LangChain's indexing API (https://python.langchain.com/docs/how_to/indexing,
hash per document plus cleanup modes) and the chunk-level change detection in
LiveVectorLake (https://arxiv.org/abs/2601.05270), without the framework or the database.

Guards, all for things that fail silently otherwise:
  - shrink guard : if too much of the index would vanish, refuse. usually that's a parser
                   that crashed halfway, not someone deleting a third of the docs
  - model check  : different --model means nothing is reusable. vectors from two models in
                   one collection still return scores, they just mean nothing
  - drift()      : compares the manifest to what the vector DB really holds, since the two
                   go out of step as soon as a run dies in between

Requires: stdlib only (you bring the embedder and the vector DB)

Usage:
    python index_sync.py --demo
    python index_sync.py chunks.json --manifest index.json --model bge-m3 --plan plan.json
    # ... apply plan.json to your vector DB, then, only if that worked:
    python index_sync.py --commit plan.json --manifest index.json
    python index_sync.py chunks.json --manifest index.json --model bge-m3 --partial  # only some docs
    python index_sync.py --drift live.json --manifest index.json    # {chunk_id: text_hash} from the DB

    from index_sync import make_plan, apply_plan, load_manifest, save_manifest
    plan = make_plan(chunks, load_manifest("index.json"), model="bge-m3")
    apply_plan(plan, chunks, store, embedder=model.encode)   # store: see MemoryStore
    save_manifest(plan["manifest"], "index.json")            # last, never before the DB write
"""

import os
import sys
import json
import hashlib
import logging
import argparse
from collections import Counter
from typing import Any, Callable

log = logging.getLogger("index_sync")
logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")

# refuse if more than this share of indexed chunks would disappear. normal churn is a few
# percent per run, a broken parser or an empty mount is most of the corpus at once
DEFAULT_MAX_SHRINK = 0.2

# first one found on the chunk (or chunk["metadata"]) names the document
DOC_KEYS = ("doc_id", "doc_name", "source", "source_path")


class ShrinkError(RuntimeError):
    pass


def _hash(s: str) -> str:
    # exact text, no whitespace cleanup: the hash has to describe what was really embedded.
    # if your parser isn't deterministic, normalize in the chunker
    return hashlib.sha256(s.encode()).hexdigest()[:32]


def _doc_of(chunk: dict, doc_key: str | None) -> str:
    for src in (chunk, chunk.get("metadata") or {}):
        for k in (doc_key,) if doc_key else DOC_KEYS:
            if src.get(k) is not None:
                return str(src[k])
    return ""


def fingerprint(chunks: list[dict], text_key: str = "text", doc_key: str | None = None,
                ignore: tuple[str, ...] = ()) -> dict[str, dict[str, str]]:
    """chunk_id -> {"text": hash, "meta": hash of every other field, "doc": name}"""
    out: dict[str, dict[str, str]] = {}
    for c in chunks:
        cid = str(c["chunk_id"])
        if cid in out:
            # the DB would keep whichever came last and you'd never know the other existed
            raise ValueError(f"duplicate chunk_id {cid!r}, two files with the same name?")
        meta = {k: v for k, v in c.items() if k not in (text_key, "chunk_id", *ignore)}
        if isinstance(meta.get("metadata"), dict):
            meta["metadata"] = {k: v for k, v in meta["metadata"].items() if k not in ignore}
        out[cid] = {"text": _hash(c[text_key]), "doc": _doc_of(c, doc_key),
                    "meta": _hash(json.dumps(meta, sort_keys=True, default=str))}
    return out


def make_plan(
    chunks: list[dict[str, Any]],
    manifest: dict[str, Any],
    model: str,
    partial: bool = False,
    max_shrink: float = DEFAULT_MAX_SHRINK,
    text_key: str = "text",
    doc_key: str | None = None,
    ignore: tuple[str, ...] = (),
) -> dict[str, Any]:
    """
    partial: `chunks` holds complete docs, but not all of them. docs that aren't in there
    are left alone instead of deleted. the catch: a partial run can never notice a removed
    document, so do a full one now and then.

    ignore: metadata fields that change every run (ingested_at and friends). leave them in
    and every chunk gets a payload update every time.
    """
    old = manifest.get("chunks", {})
    new = fingerprint(chunks, text_key, doc_key, ignore)

    if partial:
        if any(not v["doc"] for v in new.values()):
            raise ValueError("partial sync needs a document name on every chunk, set doc_key")
        docs = {v["doc"] for v in new.values()}
        untouched = {cid: v for cid, v in old.items() if v["doc"] not in docs}
        if clash := untouched.keys() & new.keys():
            raise ValueError(f"chunk_id {min(clash)!r} already belongs to another document")
    else:
        untouched = {}

    target = {**untouched, **new}

    # net loss per doc, not raw deletes: with content-hash ids every edit is a delete plus
    # an add, and that shouldn't look like data loss
    before, after = Counter(v["doc"] for v in old.values()), Counter(v["doc"] for v in target.values())
    lost = {d: n - after[d] for d, n in before.items() if n > after[d]}
    shrink = sum(lost.values()) / len(old) if old else 0.0
    if shrink > max_shrink:
        worst = ", ".join(f"{d or '(no doc)'} -{n}" for d, n in Counter(lost).most_common(5))
        raise ShrinkError(f"{shrink:.0%} of indexed chunks would disappear ({worst}). "
                          f"raise max_shrink if that's really what you want")

    model_changed = bool(old) and manifest.get("model") != model
    if model_changed and partial:
        raise ValueError(f"model changed ({manifest.get('model')} -> {model}), that needs a full sync")
    if model_changed:
        log.warning(f"model changed ({manifest.get('model')} -> {model}), re-embedding everything. "
                    f"build a new collection and swap, don't mix vectors in the live one")

    by_text: dict[str, str] = {}
    if not model_changed:
        for cid, v in old.items():
            by_text.setdefault(v["text"], cid)

    plan: dict[str, Any] = {"embed": [], "reuse": [], "metadata": [], "unchanged": 0}
    for cid, v in new.items():
        prev = None if model_changed else old.get(cid)
        if prev and prev["text"] == v["text"]:
            if prev["meta"] == v["meta"]:
                plan["unchanged"] += 1
            else:
                plan["metadata"].append(cid)
        elif v["text"] in by_text:
            plan["reuse"].append({"chunk_id": cid, "from": by_text[v["text"]]})
        else:
            plan["embed"].append(cid)
    plan["delete"] = [cid for cid in old if cid not in target]
    plan["manifest"] = {"model": model, "chunks": target}
    return plan


def apply_plan(plan: dict[str, Any], chunks: list[dict], store: Any,
               embedder: Callable[[list[str]], Any], text_key: str = "text") -> int:
    """
    run the plan against a store with get/upsert/set_payload/delete (see MemoryStore for
    the shape). returns how many texts were embedded. safe to rerun after a crash, as long
    as you only save the manifest once this returns.
    """
    by_id = {str(c["chunk_id"]): c for c in chunks}
    hashes = plan["manifest"]["chunks"]

    # read every vector we want to copy before writing anything. ids shift in chains
    # (a#1 -> a#2 -> a#3), copy one at a time and you read what you just overwrote
    found = store.get(sorted({r["from"] for r in plan["reuse"]}))
    vectors: dict[str, Any] = {}
    to_embed = list(plan["embed"])
    for r in plan["reuse"]:
        want = hashes[r["chunk_id"]]["text"]
        # the manifest can lie if the last run died halfway: that id may already hold
        # another chunk's vector. the hash stored next to the vector can't
        vec, have = found.get(r["from"], (None, None))
        if have == want:
            vectors[want] = vec
        else:
            to_embed.append(r["chunk_id"])

    # boilerplate repeats across docs, embed each distinct text once
    texts = {hashes[cid]["text"]: by_id[cid][text_key] for cid in to_embed}
    texts = {h: t for h, t in texts.items() if h not in vectors}
    if texts:
        vectors.update(zip(texts, embedder(list(texts.values())), strict=True))

    writes = plan["embed"] + [r["chunk_id"] for r in plan["reuse"]]
    store.upsert([(cid, vectors[hashes[cid]["text"]], hashes[cid]["text"], by_id[cid]) for cid in writes])
    store.set_payload([(cid, by_id[cid]) for cid in plan["metadata"]])
    # deletes last: a duplicate for a few seconds is better than a hole
    store.delete(plan["delete"])
    return len(texts)


def drift(manifest: dict[str, Any], live: dict[str, str]) -> dict[str, list[str]]:
    """
    live: {chunk_id: text_hash} scrolled out of the vector DB. orphans are the ones that
    hurt, no future sync will delete them because the manifest doesn't know they exist
    """
    known = {cid: v["text"] for cid, v in manifest.get("chunks", {}).items()}
    return {
        "orphans": sorted(live.keys() - known.keys()),
        "missing": sorted(known.keys() - live.keys()),
        "mismatched": sorted(cid for cid in known.keys() & live.keys() if known[cid] != live[cid]),
    }


def load_manifest(path: str) -> dict[str, Any]:
    """missing file = first run"""
    if not os.path.exists(path):
        log.info(f"no manifest at {path}, treating this as a first run")
        return {}
    with open(path) as f:
        return json.load(f)


def save_manifest(manifest: dict[str, Any], path: str) -> None:
    # write then rename, half a manifest is worse than an old one
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        json.dump(manifest, f)
    os.replace(tmp, path)


class MemoryStore:
    """
    the interface apply_plan needs, on a dict. for qdrant/pgvector/etc write these four
    methods, and store text_hash in the payload, both reuse and drift() depend on it
    """

    def __init__(self) -> None:
        self.rows: dict[str, dict[str, Any]] = {}

    def get(self, ids: list[str]) -> dict[str, tuple[Any, str]]:
        return {i: (self.rows[i]["vector"], self.rows[i]["text_hash"]) for i in ids if i in self.rows}

    def upsert(self, rows: list[tuple[str, Any, str, dict]]) -> None:
        for cid, vec, text_hash, payload in rows:
            self.rows[cid] = {"vector": vec, "text_hash": text_hash, "payload": payload}

    def set_payload(self, rows: list[tuple[str, dict]]) -> None:
        for cid, payload in rows:
            self.rows[cid]["payload"] = payload

    def delete(self, ids: list[str]) -> None:
        for i in ids:
            self.rows.pop(i, None)


# --- demo ------------------------------------------------------------------------

def _corpus(docs: dict[str, list[str]], **meta: Any) -> list[dict]:
    """positional ids, like markdown_chunker.py and most others"""
    return [{"chunk_id": f"{d}#{i}", "source": d, "text": t, **meta}
            for d, paras in docs.items() for i, t in enumerate(paras)]


def _embed(texts: list[str]) -> list[str]:
    # the "vector" is just the text tagged, so a misplaced one is easy to spot
    return [f"vec({t})" for t in texts]


def _check(store: MemoryStore, chunks: list[dict]) -> None:
    """the index must look exactly like a rebuild from scratch"""
    assert {cid: (r["vector"], r["payload"]) for cid, r in store.rows.items()} == \
           {c["chunk_id"]: (f"vec({c['text']})", c) for c in chunks}


def _raises(exc: type[Exception], fn: Callable[[], Any]) -> str:
    try:
        fn()
    except exc as e:
        return str(e)
    raise AssertionError(f"expected {exc.__name__}")


def demo() -> None:
    log.setLevel(logging.ERROR)
    docs = {d: [f"{d} paragraph {i}" for i in range(n)]
            for d, n in {"handbook": 40, "pricing": 12, "runbook": 25, "old-faq": 5}.items()}
    v1 = _corpus(docs)
    store = MemoryStore()
    first = make_plan(v1, {}, "m1")
    assert apply_plan(first, v1, store, _embed) == len(v1) == 82
    _check(store, v1)
    m1 = first["manifest"]

    # a normal week: intro added to the top of the handbook, one price edited, faq removed
    docs2 = {d: list(p) for d, p in docs.items() if d != "old-faq"}
    docs2["handbook"].insert(0, "handbook: new intro")
    docs2["pricing"][3] = "pricing paragraph 3, now 20% more"
    v2 = _corpus(docs2)
    plan = make_plan(v2, m1, "m1")

    old_text = {c["chunk_id"]: c["text"] for c in v1}
    by_id_only = sum(old_text.get(c["chunk_id"]) != c["text"] for c in v2)
    never_deleted = len(old_text.keys() - {c["chunk_id"] for c in v2})
    print(f"\n82 chunks indexed. then: one paragraph added on top, one edited, one 5-chunk doc removed\n")
    print(f"{'strategy':32s} {'embedded':>9s} {'stale left':>11s}")
    print(f"{'upsert everything':32s} {len(v2):9d} {never_deleted:11d}")
    print(f"{'drop and rebuild':32s} {len(v2):9d} {0:11d}")
    print(f"{'diff by chunk_id':32s} {by_id_only:9d} {0:11d}")

    # crash simulation: the writes land, the process dies before deletes and the manifest
    crashed = MemoryStore()
    crashed.rows = {k: dict(v) for k, v in store.rows.items()}
    crashed.delete = lambda ids: (_ for _ in ()).throw(ConnectionError("db went away"))
    _raises(ConnectionError, lambda: apply_plan(plan, v2, crashed, _embed))
    del crashed.delete

    n = apply_plan(plan, v2, store, _embed)
    _check(store, v2)
    stale = len(drift(plan["manifest"], {c: r["text_hash"] for c, r in store.rows.items()})["orphans"])
    print(f"{'index_sync':32s} {n:9d} {stale:11d}")
    print(f"\nplan: embed {len(plan['embed'])}, reuse {len(plan['reuse'])}, "
          f"delete {len(plan['delete'])}, unchanged {plan['unchanged']}")
    assert (n, by_id_only, stale) == (2, 42, 0)

    # rerun from the old manifest: handbook#1 now holds paragraph 0, so trusting the
    # manifest would copy wrong vectors everywhere. the stored hash catches it
    redo = apply_plan(make_plan(v2, m1, "m1"), v2, crashed, _embed)
    _check(crashed, v2)
    print(f"rerun after a crash mid-write: index correct, {redo} embedded (slower, not wrong)")

    # nothing changed -> nothing to do
    m2 = plan["manifest"]
    noop = make_plan(v2, m2, "m1")
    assert noop["unchanged"] == len(v2) and not any(noop[k] for k in ("embed", "reuse", "metadata", "delete"))

    # metadata only, and volatile fields ignored
    tagged = _corpus(docs2, ingested_at="today")
    assert len(make_plan(tagged, m2, "m1")["metadata"]) == len(v2)
    assert make_plan(tagged, m2, "m1", ignore=("ingested_at",))["unchanged"] == len(v2)
    apply_plan(make_plan(tagged, m2, "m1"), tagged, store, _embed)
    _check(store, tagged)

    # half the corpus goes missing
    half = [c for c in v2 if c["source"] != "handbook"]
    print(f"shrink guard: {_raises(ShrinkError, lambda: make_plan(half, m2, 'm1'))}")
    assert len(make_plan(half, m2, "m1", max_shrink=1.0)["delete"]) == 41

    # partial: only pricing was re-ingested, one chunk shorter. the rest stays
    part = make_plan(_corpus({"pricing": docs2["pricing"][:-1]}), m2, "m1", partial=True)
    assert part["delete"] == ["pricing#11"] and len(part["manifest"]["chunks"]) == len(v2) - 1
    _raises(ValueError, lambda: make_plan([{"chunk_id": "x", "text": "no doc"}], m2, "m1", partial=True))

    # new model: every vector is useless
    assert len(make_plan(v2, m2, "m2")["embed"]) == len(v2)
    _raises(ValueError, lambda: make_plan(v2, m2, "m2", partial=True))

    _raises(ValueError, lambda: make_plan(v2 + v2[:1], m2, "m1"))

    live = {cid: v["text"] for cid, v in m2["chunks"].items()}
    live["ghost#0"] = live.pop("runbook#0")
    live["runbook#1"] = "something else"
    assert drift(m2, live) == {"orphans": ["ghost#0"], "missing": ["runbook#0"], "mismatched": ["runbook#1"]}
    print("\nself-checks passed")


def main():
    parser = argparse.ArgumentParser(description="Diff chunks against an index manifest, sync only what changed")
    parser.add_argument("chunks", nargs="?", help="chunks JSON (list with chunk_id, text)")
    parser.add_argument("--manifest", default="index_manifest.json")
    parser.add_argument("--model", help="embedding model name, add dims/prefix if you change those too")
    parser.add_argument("--plan", default="sync_plan.json", help="where to write the plan")
    parser.add_argument("--commit", metavar="PLAN", help="the plan is applied, make it the new manifest")
    parser.add_argument("--drift", metavar="LIVE", help="{chunk_id: text_hash} JSON dumped from the vector DB")
    parser.add_argument("--partial", action="store_true", help="input has only some docs, leave the others alone")
    parser.add_argument("--max-shrink", type=float, default=DEFAULT_MAX_SHRINK, help="1.0 turns the guard off")
    parser.add_argument("--text-key", default="text", help="the field you embed")
    parser.add_argument("--doc-key", help=f"document field (default: first of {', '.join(DOC_KEYS)})")
    parser.add_argument("--ignore", nargs="+", default=[], help="metadata fields that change every run")
    parser.add_argument("--demo", action="store_true", help="offline demo + self-checks")
    args = parser.parse_args()

    if args.demo:
        demo()
        return

    if args.commit:
        with open(args.commit) as f:
            manifest = json.load(f)["manifest"]
        save_manifest(manifest, args.manifest)
        log.info(f"{args.manifest} now lists {len(manifest['chunks'])} chunks")
        return

    if args.drift:
        if not os.path.exists(args.manifest):
            parser.error(f"no manifest at {args.manifest}")
        with open(args.drift) as f:
            report = drift(load_manifest(args.manifest), json.load(f))
        print(json.dumps(report, indent=2))
        sys.exit(1 if any(report.values()) else 0)  # nonzero so cron can shout

    if not (args.chunks and args.model):
        parser.error("need a chunks file and --model, or --commit / --drift / --demo")
    with open(args.chunks) as f:
        chunks = json.load(f)
    try:
        plan = make_plan(chunks, load_manifest(args.manifest), args.model, args.partial,
                         args.max_shrink, args.text_key, args.doc_key, tuple(args.ignore))
    except (ShrinkError, ValueError) as e:
        log.error(e)
        sys.exit(1)
    with open(args.plan, "w") as f:
        json.dump(plan, f, indent=2)
    log.info(f"embed {len(plan['embed'])}, reuse {len(plan['reuse'])}, metadata {len(plan['metadata'])}, "
             f"delete {len(plan['delete'])}, unchanged {plan['unchanged']} -> {args.plan}")


if __name__ == "__main__":
    main()
