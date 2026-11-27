"""
PII and secret redaction for chunks, run it before anything gets embedded or indexed.

Whatever you index, the system can hand back to anyone who asks the right question.
Zeng et al. 2024 (https://arxiv.org/abs/2402.16893) pulled retrieval data out of RAG
systems verbatim with plain prompts. Filtering the answer on the way out is too late
too: the vectors leak as well, Morris et al. 2023 (https://arxiv.org/abs/2310.06816)
reconstruct most 32-token inputs exactly from the embedding alone. And if you run
contextual_retrieval.py or any hosted embedder, the raw text also goes to a third
party. So scrub at ingest, before any of that.

Two things here that a pile of regexes with "[REDACTED]" gets wrong:

  1. validators. a 16-digit order number is not a credit card, 2024-11-03 12:30 is not
     a phone number. cards need a Luhn check, IBANs mod-97, IPs octets <= 255. without
     these you shred your own corpus and people turn the redactor off.

  2. keyed tokens instead of a blanket mask. "<EMAIL>" for every address means the
     index can no longer tell one customer's tickets from another's. token mode
     replaces each value with <EMAIL_3fa9c1d2>, an HMAC of the normalized value, so
     the same email gets the same placeholder in every doc and every run. redact the
     query with the same key and "tickets from dana.lee@example.com" still matches
     exactly the right chunks, with no email stored anywhere. this is pseudonymization,
     not anonymization: whoever has the key can test a guess. keep the key out of the
     index.

Detects: emails, phone numbers, credit cards, IBANs, US SSNs, IPv4, and secrets (API
keys, tokens, JWTs, private key blocks). Secrets are not PII but they end up in
wikis and tickets all the time and you want them in the index even less.

What it does NOT do: names and addresses. regex can't find those, you need NER
(Presidio, spaCy). `extra` takes any callable returning (start, end, TYPE) spans, so
plugging one in is a few lines, see the usage block.

Requires: stdlib only

Usage:
    python pii_redactor.py --demo
    export PII_REDACT_KEY=...          # any long random string, same one at query time
    python pii_redactor.py chunks.json --out redacted.json
    python pii_redactor.py chunks.json --mode mask --types EMAIL PHONE SECRET
    python pii_redactor.py chunks.json --vault vault.json     # keep the mapping to restore later
    python pii_redactor.py --query "tickets from dana.lee@example.com"

    from pii_redactor import Redactor, redact_chunks, restore
    r = Redactor(key=os.environ["PII_REDACT_KEY"])
    clean, stats = redact_chunks(chunks, r)
    q, _ = r.redact(user_query)               # same key, so placeholders line up
    answer = restore(llm_answer, r.vault)     # only if this user is allowed to see it

    # names via spaCy, if you need them
    nlp = spacy.load("en_core_web_sm")
    names = lambda t: [(e.start_char, e.end_char, "PERSON") for e in nlp(t).ents if e.label_ == "PERSON"]
    r = Redactor(key=key, extra=[names])
"""

import os
import re
import json
import hmac
import hashlib
import logging
import secrets
import argparse
from collections import Counter
from typing import Any, Callable

log = logging.getLogger("pii_redactor")
logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")

KEY_ENV = "PII_REDACT_KEY"

# 8 hex chars = 32 bits. collisions start showing up around 65k distinct values of one
# type, bump it if you have millions of distinct emails. longer also costs tokens in
# every chunk, so don't go wild
DEFAULT_TOKEN_HEX = 8

DEFAULT_FIELDS = ["text"]  # add "headings" or "source" if PII shows up in those too


# --- validators, the part that keeps false positives down ---

def _digits(s: str) -> str:
    return re.sub(r"\D", "", s)


def luhn_ok(s: str) -> bool:
    d = [int(c) for c in _digits(s)]
    if not 13 <= len(d) <= 19:
        return False
    total = 0
    for i, x in enumerate(reversed(d)):
        if i % 2:
            x = x * 2 - 9 if x > 4 else x * 2
        total += x
    return total % 10 == 0


def iban_ok(s: str) -> bool:
    s = re.sub(r"\s", "", s)
    if not 15 <= len(s) <= 34:
        return False
    # move the first four chars to the end, letters become 10..35, whole thing mod 97 == 1
    return int("".join(str(int(c, 36)) for c in s[4:] + s[:4])) % 97 == 1


def ipv4_ok(s: str) -> bool:
    return all(int(p) <= 255 for p in s.split("."))


def phone_ok(s: str) -> bool:
    # timestamps were the big false positive here: "2024-11-03 12" is 10 digits in
    # phone-looking groups
    if re.match(r"(19|20)\d\d[-.]\d\d[-.]\d\d", s):
        return False
    n = len(_digits(s))
    if s.startswith("+"):
        return 8 <= n <= 15
    # no country code: want a full national number, 10 or 11 digits covers most plans.
    # 7-digit local numbers match far too much other stuff (ranges, ids, part numbers),
    # and 12+ unprefixed digits is nearly always a tracking or order number
    return 10 <= n <= 11


# (type, pattern, validator). order is priority: when two matches overlap the earlier
# type wins, so a card number never gets half-eaten by the phone pattern
DETECTORS: list[tuple[str, re.Pattern, Callable[[str], bool] | None]] = [
    ("SECRET", re.compile(
        r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----"
        r"|\bsk-[A-Za-z0-9_-]{20,}"                 # openai / anthropic style
        r"|\bAKIA[0-9A-Z]{16}\b"                    # aws access key id
        r"|\bgh[pousr]_[A-Za-z0-9]{36,}"            # github
        r"|\bxox[abprs]-[A-Za-z0-9-]{10,}"          # slack
        r"|\beyJ[\w-]{10,}\.[\w-]{10,}\.[\w-]{10,}",  # jwt
        re.S), None),
    ("EMAIL", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"), None),
    ("IBAN", re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,3})?\b"), iban_ok),
    ("CARD", re.compile(r"\b\d(?:[ -]?\d){12,18}\b"), luhn_ok),
    # 000 / 666 / 9xx area numbers were never issued, cheap way to skip some junk
    ("SSN", re.compile(r"\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b"), None),
    # this will also hit 4-part version strings like 1.2.3.4. if your docs are full of
    # those, leave IP out with --types
    ("IP", re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?!\.?\d)"), ipv4_ok),
    # the trailing lookahead stops it matching the first 12 digits of a longer number
    ("PHONE", re.compile(
        r"(?<![\w.+-])(?:\+\d{8,15}"
        r"|(?:\+\d{1,3}[ .-]?)?(?:\(\d{2,4}\)[ .-]?)?\d{2,4}(?:[ .-]\d{2,4}){1,4})(?!\w|[ .-]\d)"), phone_ok),
]
ALL_TYPES = [t for t, _, _ in DETECTORS]


def _valid_prefix(s: str, ok: Callable[[str], bool]) -> int:
    """
    length of the longest prefix of s (cut at a space or dash) that validates, 0 if none.
    the greedy patterns happily swallow what comes next, like the CVV after a card or
    an uppercase word after an IBAN. then the checksum fails and you miss a real one.
    """
    while not ok(s):
        cut = max(s.rfind(" "), s.rfind("-"))
        if cut <= 0:
            return 0
        s = s[:cut]
    return len(s)


def _normalize(kind: str, value: str) -> str:
    # same value written two ways should get the same token
    if kind == "EMAIL":
        return value.lower()
    if kind in ("CARD", "SSN", "PHONE"):
        # known gap: "+1 415 555 0132" and "(415) 555-0132" still get different tokens,
        # use the phonenumbers lib to normalize to E.164 if that matters to you
        return _digits(value)
    if kind == "IBAN":
        return re.sub(r"\s", "", value).upper()
    return value


class Redactor:
    """
    mode="token": <TYPE_hmac>, stable per value for a given key (the default, see the
                  module docstring for why)
    mode="mask":  <TYPE>, when you don't want values linkable at all
    """

    def __init__(self, key: str | bytes | None = None, mode: str = "token",
                 types: list[str] | None = None,
                 extra: list[Callable[[str], list[tuple[int, int, str]]]] | None = None,
                 token_hex: int = DEFAULT_TOKEN_HEX):
        if mode not in ("token", "mask"):
            raise ValueError("mode must be 'token' or 'mask'")
        unknown = set(types or []) - set(ALL_TYPES)
        if unknown:
            raise ValueError(f"unknown types {sorted(unknown)}, pick from {ALL_TYPES}")
        if key is None and mode == "token":
            # works, but tokens change every run, so a query redacted tomorrow won't
            # match an index built today
            log.warning(f"no key given, using a random one. set {KEY_ENV} for stable tokens")
            key = secrets.token_bytes(32)
        self.key = key.encode() if isinstance(key, str) else key
        self.mode = mode
        self.types = set(types or ALL_TYPES)
        self.extra = extra or []
        self.token_hex = token_hex
        # placeholder -> original. this file IS the PII, treat it like the source data
        self.vault: dict[str, str] = {}

    def find(self, text: str) -> list[tuple[int, int, str]]:
        """non-overlapping (start, end, TYPE) spans, sorted by position"""
        spans: list[tuple[int, int, str]] = []
        cands = [s for fn in self.extra for s in fn(text)]  # your detectors outrank the regexes
        for kind, pat, ok in DETECTORS:
            if kind not in self.types:
                continue
            for m in pat.finditer(text):
                end = m.start() + _valid_prefix(m.group(), ok) if ok else m.end()
                if end > m.start():
                    cands.append((m.start(), end, kind))
        for s, e, kind in cands:
            if all(e <= s2 or s >= e2 for s2, e2, _ in spans):
                spans.append((s, e, kind))
        return sorted(spans)

    def _placeholder(self, kind: str, value: str) -> str:
        if self.mode == "mask":
            return f"<{kind}>"
        # type goes into the mac so the same digits as a phone and as a card don't link
        mac = hmac.new(self.key, f"{kind}:{_normalize(kind, value)}".encode(), hashlib.sha256)
        ph = f"<{kind}_{mac.hexdigest()[:self.token_hex]}>"
        self.vault.setdefault(ph, value)
        return ph

    def redact(self, text: str) -> tuple[str, list[dict[str, Any]]]:
        """
        returns (redacted text, findings). findings carry type and offsets into the
        original text but never the value, so you can log them without the log
        becoming the leak.
        """
        out, pos, findings = [], 0, []
        for s, e, kind in self.find(text):
            out += [text[pos:s], self._placeholder(kind, text[s:e])]
            findings.append({"type": kind, "start": s, "end": e})
            pos = e
        out.append(text[pos:])
        return "".join(out), findings


def redact_chunks(chunks: list[dict], redactor: Redactor,
                  fields: list[str] = DEFAULT_FIELDS) -> tuple[list[dict], Counter]:
    """redacts the given string fields on a copy of each chunk, adds `_pii` counts per chunk"""
    out, total = [], Counter()
    for c in chunks:
        c, counts = dict(c), Counter()
        for f in fields:
            if isinstance(c.get(f), str):
                c[f], found = redactor.redact(c[f])
                counts.update(x["type"] for x in found)
        if counts:
            c["_pii"] = dict(counts)
        total.update(counts)
        out.append(c)
    return out, total


def restore(text: str, vault: dict[str, str]) -> str:
    """
    put the originals back, e.g. into the final answer for a user who is allowed to see
    them. the LLM only ever saw placeholders. unknown placeholders are left as they are.
    """
    return re.sub(r"<[A-Z]+_[0-9a-f]+>", lambda m: vault.get(m.group(), m.group()), text)


# --- demo ---

def _demo_chunks() -> tuple[list[dict], dict[str, int], int]:
    # built at runtime on purpose: key-shaped literals in a repo set off secret
    # scanners and can get your push blocked
    api_key = "sk-" + "a1B2c3D4" * 4
    gh_token = "gh" + "p_" + "x9Y8" * 9
    texts = [
        "Ticket 4411: dana.lee@example.com asked for a refund on the annual plan, approved 2024-11-03.",
        "Ticket 4412: omar.haddad@example.com asked for a refund on the monthly plan, still pending.",
        "Ticket 4413: follow up with Dana.Lee@example.com, refund went to card 4111 1111 1111 1111 123.",
        "Call her on +1 415 555 0132 or the office line (415) 555-0199 before Friday.",
        "Wire to IBAN DE89 3704 0044 0532 0130 00 REF 88213, SSN on file is 123-45-6789.",
        f"Staging box is 10.20.30.40, deploy with OPENAI_API_KEY={api_key} and token {gh_token}.",
        # lookalikes, none of these should be touched
        "Order 1234 5678 9012 3456 shipped 2024-11-03 12:30, tracking 9400 1000 0000.",
        "Needs python 3.11.2 and numpy 1.26.4. Batch 100-200 ran in 3.5 hours, 250.300.1.1 is not an address.",
        "Chunk overlap of 64 tokens with top_k=10 worked best in the 2023-2024 runs.",
    ]
    chunks = [{"chunk_id": f"c{i}", "text": t} for i, t in enumerate(texts)]
    expected = {"EMAIL": 3, "CARD": 1, "PHONE": 2, "IBAN": 1, "SSN": 1, "IP": 1, "SECRET": 2}
    return chunks, expected, 6  # first 6 have PII, the rest are clean


def _toy_search(query: str, chunks: list[dict]) -> dict[str, float]:
    """idf-weighted term overlap, a stand-in for BM25 that's enough to show the effect"""
    import math
    tok = lambda t: {w.strip(".") for w in re.findall(r"<\w+>|[\w.@+-]+", t.lower())}
    docs = {c["chunk_id"]: tok(c["text"]) for c in chunks}
    q = tok(query)
    df = Counter(w for d in docs.values() for w in d)
    return {cid: sum(math.log(1 + len(docs) / df[w]) for w in q & d) for cid, d in docs.items()}


def demo() -> None:
    chunks, expected, n_dirty = _demo_chunks()
    key = "demo-key-not-a-real-one"

    print("=" * 100)
    print("  1. detection: 6 chunks with PII/secrets, 3 with lookalikes (order no, timestamp, versions)\n")
    r = Redactor(key=key)
    clean, stats = redact_chunks(chunks, r)
    for c in clean:
        print(f"  {c['chunk_id']}  {c['text']}")
    print(f"\n  found: {dict(stats)}")

    # same patterns with the validators switched off, to show what they buy you
    naive_fp = sum(1 for c in chunks[n_dirty:] for _, pat, _ in DETECTORS if pat.search(c["text"]))
    fp = sum(1 for c in clean[n_dirty:] if "_pii" in c)
    print(f"  false positives on the 3 clean chunks: {fp} with validators, "
          f"{naive_fp} pattern hits without")

    assert dict(stats) == expected, f"expected {expected}, got {dict(stats)}"
    assert fp == 0 and naive_fp > 0
    assert all(c["text"] == o["text"] for c, o in zip(clean[n_dirty:], chunks[n_dirty:]))
    # nothing sensitive survived
    blob = " ".join(c["text"] for c in clean)
    for leaked in ["example.com", "4111", "0132", "0199", "DE89", "6789", "10.20.30.40", "a1B2", "x9Y8"]:
        assert leaked not in blob, f"{leaked} leaked"
    # the CVV after the card is not part of the card, and the trailing REF is not IBAN
    assert " 123." in clean[2]["text"] and "REF 88213" in clean[4]["text"]

    print("\n" + "=" * 100)
    print("  2. can you still retrieve by the redacted value? query: tickets about one customer\n")
    query = "refund status dana.lee@example.com"
    dana, omar = ["c0", "c2"], "c1"
    rows = {}
    for label, red in [("raw (no redaction)", None),
                       ("mask  <EMAIL>", Redactor(mode="mask")),
                       ("token <EMAIL_hmac>", Redactor(key=key))]:
        docs = redact_chunks(chunks, red)[0] if red else chunks
        q = red.redact(query)[0] if red else query
        scores = _toy_search(q, docs)
        # margin: how far the worst of dana's chunks sits above the other customer's
        rows[label] = min(scores[c] for c in dana) - scores[omar]
        print(f"  {label:<20} query -> {q}")
        print(f"  {'':<20} dana c0={scores['c0']:.2f} c2={scores['c2']:.2f}  "
              f"omar c1={scores['c1']:.2f}  margin={rows[label]:+.2f}")
    assert rows["mask  <EMAIL>"] <= 0, "mask mode should not be able to separate customers"
    assert rows["token <EMAIL_hmac>"] > 0, "token mode should keep them separable"
    print("\n  mask loses the customer (margin <= 0), token keeps it with no email in the index.")
    print("  note this is exact-match territory: BM25 / hybrid picks the token up, a dense")
    print("  embedder alone mostly won't, an 8-char hex string means nothing to it.")

    print("\n" + "=" * 100)
    print("  3. stability and restore\n")
    r2 = Redactor(key=key)
    a, _ = r2.redact("mail dana.lee@example.com")
    b, _ = r2.redact("mail DANA.LEE@EXAMPLE.COM")
    c, _ = Redactor(key="another-key").redact("mail dana.lee@example.com")
    print(f"  same key, different casing : {a}  |  {b}")
    print(f"  different key              : {c}")
    assert a == b and a != c
    assert r.redact(clean[0]["text"])[0] == clean[0]["text"], "redacting twice should be a no-op"
    answer = f"The refund was approved, I emailed {a.split()[-1]} to confirm."
    restored = restore(answer, r2.vault)
    print(f"  llm answer : {answer}\n  restored   : {restored}")
    assert "dana.lee@example.com" in restored

    assert luhn_ok("4111 1111 1111 1111") and not luhn_ok("1234 5678 9012 3456")
    assert iban_ok("GB82 WEST 1234 5698 7654 32") and not iban_ok("GB82 WEST 1234 5698 7654 33")
    assert not phone_ok("2024-11-03 12") and phone_ok("+4915112345678")
    print("\n  self-checks passed")


def main():
    parser = argparse.ArgumentParser(description="Redact PII and secrets from chunks before indexing")
    parser.add_argument("chunks", nargs="?", help="chunks JSON (list of objects with a text field)")
    parser.add_argument("--out", default="redacted.json")
    parser.add_argument("--mode", choices=["token", "mask"], default="token")
    parser.add_argument("--types", nargs="+", choices=ALL_TYPES, default=None,
                        help="only redact these (default: all)")
    parser.add_argument("--fields", nargs="+", default=DEFAULT_FIELDS,
                        help="string fields to redact on each chunk")
    parser.add_argument("--vault", help="write placeholder -> original here. this file is sensitive")
    parser.add_argument("--query", help="redact one query string with the same key and print it")
    parser.add_argument("--demo", action="store_true", help="offline demo on synthetic chunks")
    args = parser.parse_args()

    if args.demo:
        demo()
        return
    if not (args.chunks or args.query):
        parser.error("need a chunks file, --query, or --demo")

    redactor = Redactor(os.environ.get(KEY_ENV), args.mode, args.types)
    if args.query:
        print(redactor.redact(args.query)[0])
    if not args.chunks:
        return

    with open(args.chunks) as f:
        chunks = json.load(f)
    clean, stats = redact_chunks(chunks, redactor, args.fields)
    with open(args.out, "w") as f:
        json.dump(clean, f, indent=2, ensure_ascii=False)
    n_hit = sum(1 for c in clean if "_pii" in c)
    log.info(f"{n_hit}/{len(clean)} chunks had something, {dict(stats) or 'nothing found'}")
    log.info(f"wrote {args.out}")
    if args.vault:
        with open(args.vault, "w") as f:
            json.dump(redactor.vault, f, indent=2, ensure_ascii=False)
        log.info(f"wrote {len(redactor.vault)} mappings to {args.vault}, keep it out of git")


if __name__ == "__main__":
    main()
