# rag-utils
scripts and code useful for rag, a collection of what I have learned and have used while working on rag pipelines

Each script is standalone — no framework, no shared package to install, copy the one you need. Roughly, they slot into a pipeline like this:

```
ingest      docx_to_chunks.py · pdf_to_markdown.py
chunk       markdown_chunker.py · semantic_chunker.py · chunk_overlap_merger.py · chunk_quality_scorer.py · semantic_dedup.py
scrub       pii_redactor.py (before anything gets embedded or sent to an API)
enrich      contextual_retrieval.py · late_chunking.py · embedding_cache.py
index       binary_quant_index.py · index_sync.py (re-embed only what changed, delete what's gone)
cache       semantic_cache.py (asked before? skip everything below)
filter      self_query_filter.py ("Atlas pricing in the EU" → product=Atlas, region=eu)
retrieve    hybrid_retriever.py · query_expander.py
rerank      cross_encoder_reranker.py · context_pruner.py · recency_rerank.py (current vs. as-of-2021)
guard       injection_scanner.py (is a retrieved chunk trying to give orders?)
expand      small_to_big.py (small hits → surrounding window / parent section)
pack        context_window_packer.py
gate        sufficient_context.py (should we answer at all?)
evaluate    eval_set_generator.py → retrieval_eval.py (did we find it?) · answer_eval.py (did we use it?)
            retrieval_ab_test.py (is the difference real?)
observe     rag_tracer.py
```

---

### `docx_to_chunks.py`
Converts `.docx` files into chunks ready for vector database ingestion. Uses [Docling](https://github.com/DS4SD/docling) for document parsing and its `HybridChunker` for splitting. Extracts images (PNG) and tables (CSV + JSON) into a `media/` directory and embeds references to them in each chunk's metadata. Optionally uses a HuggingFace tokenizer so chunk sizes stay aligned with the target embedding model's token limits.

**Deps:** `docling`, `docling-core`, `pandas`, `pillow`, `transformers` (optional)
```
python docx_to_chunks.py   # reads docs/, writes chunks_output.json
```

### `retrieval_eval.py`
Offline retrieval evaluation. Reads a JSONL file where each line has `query`, `retrieved_ids` (ranked), and `relevant_ids` (ground truth). Computes Hit@k, Precision@k, Recall@k, MRR, NDCG@k, and MAP. Includes a `--generate-sample` flag to create test data.

**Deps:** stdlib only
```
python retrieval_eval.py --generate-sample sample.jsonl
python retrieval_eval.py sample.jsonl --k 1 5 10
```

### `chunk_quality_scorer.py`
Scores chunks on five text-quality signals: token count (prefers 60–400), type-token ratio (information density), stopword ratio, sentence completeness (starts capital, ends punctuation), and heading-text overlap. Weighted average → a 0–1 quality score. Useful for filtering noise before indexing.

**Deps:** stdlib only
```
python chunk_quality_scorer.py chunks_output.json --min-score 0.4 --out filtered.json
```

### `chunk_overlap_merger.py`
Finds and merges consecutive chunks that share overlapping text — common when using sliding-window chunking or ingesting the same document through multiple pipelines. Detects overlaps by matching suffixes of chunk N against prefixes of chunk N+1, then stitches them without the repeated portion.

**Deps:** stdlib only
```
python chunk_overlap_merger.py chunks.json --overlap-chars 80 --show-merges
```

### `context_window_packer.py`
Given retrieved chunks with scores and a token budget, greedily selects the best subset to fit in the context window. Sorts by score-per-token (fractional knapsack) so high-value, low-cost chunks always win. Also deduplicates by `chunk_id` and supports a minimum score threshold. Falls back to character-based token estimation if tiktoken isn't installed.

**Deps:** `tiktoken` (optional)
```
python context_window_packer.py results.json --budget 4000 --min-score 0.5 --print-context
```

### `query_expander.py`
Two query expansion techniques to improve retrieval recall. **Multi-query:** rephrases the query N ways (different angles/specificity), runs retrieval for each, and merges results. **HyDE:** generates a hypothetical answer document and uses its embedding as the retrieval query instead — the answer lives closer to real answers in embedding space than the question does. Both use the Claude API (Haiku by default for speed).

**Deps:** `anthropic`, `ANTHROPIC_API_KEY` env var
```
python query_expander.py --query "what causes gradient vanishing?" --mode both
```

### `pdf_to_markdown.py`
Converts PDFs to clean Markdown using `pdfplumber`. Detects two-column layouts (splits and processes each column), converts tables to Markdown table syntax, infers headings from font size ratios, and removes repeated header/footer lines. Does not handle scanned PDFs (no OCR).

**Deps:** `pdfplumber`
```
python pdf_to_markdown.py paper.pdf --out paper.md
python pdf_to_markdown.py *.pdf --out-dir markdown/
```

### `rag_tracer.py`
Lightweight span-based tracer for RAG pipelines. Records named spans with latency, token counts, and custom metadata. Works as both a context manager and a `@traced()` decorator. Writes JSON Lines to a trace file for analysis. Thread-safe, zero overhead when `TRACING_ENABLED=false`. Includes a `print_summary()` that renders a timing tree.

**Deps:** stdlib only
```python
with tracer.span("retrieval", query=q) as s:
    results = search(q)
    s.set(n_results=len(results))

tracer.print_summary()
tracer.flush()   # writes to rag_traces.jsonl
```

### `embedding_cache.py`
SQLite-backed disk cache for embeddings. Hashes `(model_id, text)` pairs so the same text is never re-embedded twice across runs. Supports batch encoding with cache hits, configurable TTL, and any embedder callable (sentence-transformers, OpenAI, Cohere, etc.). Thread-safe via SQLite WAL mode + thread-local connections.

**Deps:** `numpy`, `sentence-transformers` (or any embedder)
```python
cache = EmbeddingCache("embeddings.db", model_id="all-MiniLM-L6-v2")
embeddings = cache.encode(model.encode, texts)   # hits cache on second call
```

### `semantic_dedup.py`
Near-duplicate chunk removal. First does a free exact-dedup pass (MD5 hash). Then either embeds all chunks and does greedy cosine-similarity dedup (prefers higher-quality chunks, skips anything above the similarity threshold), or falls back to character k-shingle Jaccard similarity for a dep-free mode. Threshold is configurable — 0.92 for near-dups, lower for aggressive dedup.

**Deps:** `numpy`, `sentence-transformers` (embedding mode) or stdlib (jaccard mode)
```
python semantic_dedup.py chunks.json --threshold 0.92 --out deduped.json
python semantic_dedup.py chunks.json --mode jaccard --threshold 0.7
```

### `hybrid_retriever.py`
Combines BM25 sparse retrieval (via `rank-bm25`) with dense vector search (FAISS or numpy fallback), fused using Reciprocal Rank Fusion. RRF avoids needing to normalize scores across retrieval systems — each system contributes rank-based votes. Exposes a `HybridRetriever` class importable into any pipeline, plus a standalone `rrf_fuse()` function for custom fusion.

**Deps:** `numpy`, `rank-bm25`, `faiss-cpu` (optional), `sentence-transformers` (for dense)
```
python hybrid_retriever.py --demo
python hybrid_retriever.py --index chunks.json --query "what is RAG?" --top-k 5
```
```python
retriever = HybridRetriever(chunks, embedder=model.encode)
results = retriever.search("how does chunking work?", top_k=10)
```

### `contextual_retrieval.py`
Implements [Anthropic's Contextual Retrieval](https://www.anthropic.com/news/contextual-retrieval) (Sept 2024): before indexing, each chunk gets a short LLM-written blurb prepended that situates it in its parent document — resolving the pronouns, acronyms and relative dates that make an isolated chunk unretrievable. Reported ~49% fewer retrieval failures combined with contextual BM25, ~67% with a reranker on top. The naive implementation is ruinously expensive (you resend the whole document per chunk), so this one puts the document in a **prompt-cache prefix** — chunk N+1 reads it at 0.1x input price — warms the cache with a single serial call before fanning out, and prints the cache hit rate and cost saved so you can prove it worked.

**Deps:** `anthropic`, `ANTHROPIC_API_KEY` env var
```
python contextual_retrieval.py chunks.json --out contextual_chunks.json
python contextual_retrieval.py chunks.json --limit 20   # dry run, check the cost first
```

### `cross_encoder_reranker.py`
The stage between `hybrid_retriever.py` and `context_window_packer.py`. Bi-encoders embed query and document separately, so the model must compress a document into a vector *before* knowing what will be asked of it; a cross-encoder concatenates the pair and runs full attention across both. Far more accurate, far too slow to run over a corpus — so retrieve top-100 cheaply, rerank to top-5 here. Three tools: `CrossEncoderReranker` (local `bge-reranker-v2-m3`, free and fast — the default), `LLMReranker` (listwise permutation via Claude, [RankGPT](https://arxiv.org/abs/2304.09542)-style with a sliding window so a good doc at rank 40 can reach rank 1), and `mmr()` for diversity — so your top-5 isn't five paraphrases of the same paragraph. Supports an absolute `--min-score` cutoff, which lets the pipeline return *nothing* rather than hand the LLM five irrelevant chunks.

**Deps:** `numpy`, `sentence-transformers` (cross-encoder), `anthropic` (LLM rerank)
```
python cross_encoder_reranker.py --demo
python cross_encoder_reranker.py results.json --query "what is RRF?" --top-k 5 --min-score 0
```

### `semantic_chunker.py`
Splits on meaning instead of character count. Embeds each sentence (with a context buffer, so a short sentence isn't judged alone), measures cosine distance between consecutive sentences, and cuts where the topic shifts. The threshold is derived from the document's own distance distribution — a fixed number never transfers between corpora — via `percentile`, `stddev`, or `gradient` (cut at inflection points; for dense single-topic docs where absolute distance stays low and the *change* is the signal). Merges undersized chunks and hard-splits oversized ones so output still respects your embedding model's token limit. Ships with a stdlib hashing embedder so it runs with no model download.

**Deps:** `numpy`, `sentence-transformers` (optional — falls back to lexical hashing)
```
python semantic_chunker.py doc.md --model all-MiniLM-L6-v2 --out chunks.json
python semantic_chunker.py doc.md --method gradient --threshold 90 --max-tokens 400
```

### `late_chunking.py`
[Late Chunking](https://arxiv.org/abs/2409.04701) (Günther et al. 2024) — chunk *after* embedding, not before. A chunk reading *"It was founded in 1209"* has no idea it's about Cambridge, so no query about Cambridge retrieves it. This runs the whole document through a long-context encoder, keeps the **per-token** embeddings (each has already attended over the entire document), and only then applies chunk boundaries by mean-pooling the tokens inside each chunk's character span. Same chunks, same model, same vector count — but conditioned on the full document, and one forward pass instead of N. Fixes the same disease as `contextual_retrieval.py`, for free, with no LLM. Documents past the context limit use overlapping macro-windows with cross-window pooling. `--demo` reproduces the paper's result: chunks that never say "Cambridge" go from 0.69–0.72 similarity to 0.83–0.84 (spread against the naming chunk collapses from 0.157 to 0.037).

**Deps:** `torch`, `transformers`, `numpy` (needs a fast tokenizer for offset mapping)
```
python late_chunking.py --demo
python late_chunking.py chunks.json --doc source.md --out embeddings.npz
```

### `answer_eval.py`
`retrieval_eval.py` scores whether you **found** the right chunks; this scores what the LLM then **did** with them. Five LLM-judged metrics, each decomposed into atomic claims rather than asking a model for a vibes-based 1–10 score: **faithfulness** (share of answer claims actually supported by the retrieved context — your hallucination rate), **answer_relevance** (reverse-engineers questions from the answer and compares to the real one; catches evasion), **context_precision** (how much of what you retrieved was useful), **context_recall** (ceiling on faithfulness — the generator can't cite what you never gave it, so this isolates blame between retriever and generator), and **citation verification** (does `[2]` actually say that?). Metric framing follows [RAGAS](https://arxiv.org/abs/2309.15217), reimplemented with no framework so you can read and edit the judge prompts.

**Deps:** `anthropic`, `ANTHROPIC_API_KEY` env var
```
python answer_eval.py --generate-sample sample.jsonl
python answer_eval.py evals.jsonl --out report.json
```

### `eval_set_generator.py`
Nobody hand-labels 200 queries, so most RAG systems ship with no evaluation and "did that change help?" gets answered by vibes. This builds the golden set from the corpus you already have — and because every question is generated *from* known chunks, the `relevant_ids` labels come free. Four question types: `simple`, `multi_hop` (needs two chunks from one document — breaks naive top-1 retrieval, which is the point), `reasoning` (kills lexical-only retrievers), and `unanswerable` (plausible, on-topic, not in the corpus — the only way to measure whether your system abstains instead of confabulating; most eval sets omit these and they're the ones that catch real production failures). Every question then passes an independent **critique gate** scoring groundedness / standalone-ness / specificity, and anything below threshold is dropped — ungated synthetic questions are worse than no eval set, since they encode the generator's confusion as ground truth. Rejects are returned rather than discarded: a high rejection rate means your *chunks* are too fragmented to answer anything, and no retriever will save you. Output feeds straight into `retrieval_eval.py`.

**Deps:** `anthropic`, `ANTHROPIC_API_KEY` env var
```
python eval_set_generator.py chunks.json --n 50 --out golden.jsonl
python retrieval_eval.py golden.jsonl --k 1 5 10     # ...then measure
```

### `binary_quant_index.py`
Shrinks the dense index 32x–256x by stacking two compressions that work on different axes: **Matryoshka truncation** ([Kusupati et al. 2022](https://arxiv.org/abs/2205.13147) — keep the leading dims of an MRL-trained model, re-normalize) and **binary quantization** (1 bit per dim, searched by XOR + popcount). Binary alone loses recall; the step that makes it usable is **rescoring** — oversample candidates by Hamming distance, then rescore them with the full-precision *query* against the ±1 docs, which recovers most of the loss at zero extra memory. `--demo` (or `--embeddings` on your own `.npz`) prints the tradeoff table: on the synthetic MRL-style set, 768 dims binary keeps hit@10 at 1.00 (32x smaller), and 192 dims goes from 0.86 → 0.95 with rescoring (128x smaller). Only truncate models trained for it — on a non-MRL model truncation is just damage.

**Deps:** `numpy`
```
python binary_quant_index.py --demo
python binary_quant_index.py --embeddings late_embeddings.npz --dims 1024 256 128 --oversample 4
```
```python
index = BinaryIndex(doc_embeddings, dims=256)
hits = index.search(query_embedding, top_k=10, oversample=4)   # [(idx, score), ...]
```

### `context_pruner.py`
Reranking picks which *chunks* to keep; this drops the *sentences* inside them that don't help. A kept 400-token chunk usually answers in one or two sentences, and the filler around it costs tokens and distracts the generator. Implements [Provence](https://arxiv.org/abs/2501.16214) (Chirkova et al., NAVER, ICLR 2025): a cross-encoder that labels each sentence keep/drop for the query and emits a rerank score from the same forward pass — so rerank + prune is one model call. Pruning is dynamic: an irrelevant chunk prunes to nothing (and is dropped before packing), a dense one keeps everything; no fixed compression ratio to tune. Reported up to ~80% compression with equal or better answers. A `sentence` backend approximates it with the cross-encoder you already have (per-sentence scores, threshold relative to the chunk's best sentence, optional neighbour window) for when `trust_remote_code` isn't an option. On the demo, both backends cut 67% of the characters and empty the off-topic chunk.

**Deps:** `transformers`, `torch`, `nltk` (provence) or `sentence-transformers` (sentence backend)
```
python context_pruner.py --demo
python context_pruner.py reranked.json --query "what is RRF?" --out pruned.json
python context_pruner.py reranked.json --query "what is RRF?" --backend sentence
```

### `sufficient_context.py`
Most RAG hallucinations aren't the generator ignoring good context — they're the generator answering confidently from context that never had the answer. Implements the **sufficient context** framing from [Joren et al.](https://arxiv.org/abs/2411.06037) (Google, ICLR 2025): an LLM autorater labels each (query, context) pair sufficient / insufficient *without needing a ground-truth answer*, so it runs in production, not just in eval. The paper found frontier models rarely abstain on insufficient context, and that self-confidence alone is a weak abstention signal — combining the two in a tiny logistic model (**selective generation**) raised accuracy on answered queries by 2–10%. `SelectiveGate` does exactly that: four weights, fit on a labeled eval set, thresholded to a target coverage, with the coverage/accuracy curve printed against confidence-only so you can see whether the extra call earns its keep. Also prints the paper's 2x2 diagnosis — *insufficient + wrong* is a retrieval/abstention problem, *sufficient + wrong* is a generator problem. `--demo` runs offline on synthetic ratings.

**Deps:** `anthropic`, `ANTHROPIC_API_KEY` env var
```
python sufficient_context.py --demo
python sufficient_context.py evals.jsonl --fit gate.json --coverage 0.8
python sufficient_context.py new.jsonl --gate gate.json   # adds _answer: true/false
```

### `retrieval_ab_test.py`
`retrieval_eval.py` gives you one mean per metric, and on a 30 to 50 query eval set a +0.03 MRR bump is usually just a few queries swapping rank 1 and rank 2. This takes two runs in the same JSONL format (baseline and candidate, joined on `query_id` or `query`) and tests the per-query differences: a **paired randomization test** (sign flips), a **paired bootstrap CI** on the delta, **Holm-Bonferroni** correction across metrics, win/tie/loss counts, and how many queries you'd need for 80% power at a given effect. Pairing is what gives you the power here, since query difficulty swings scores far more than the system change does. The randomization test is the one [Smucker, Allan & Carterette (CIKM 2007)](https://doi.org/10.1145/1321440.1321528) recommend for IR evals; sign and Wilcoxon tests disagree with it and are best skipped. On the demo, the same system run twice "drops" hit@1 by 0.10 on 40 queries (p=0.44, correctly not significant), and a real +0.1 gap stays invisible at 30 queries but is clearly significant at 400 (p_holm=0.01, CI fully above zero). Shuffling the `--generate-sample` rankings gives a +0.15 recall@5 "win" that also comes out as noise.

**Deps:** stdlib only
```
python retrieval_ab_test.py --demo
python retrieval_ab_test.py baseline.jsonl candidate.jsonl --metrics mrr ndcg@10 --mde 0.02
python retrieval_ab_test.py baseline.jsonl candidate.jsonl --out ab_report.json
```
```python
report = compare(records_a, records_b, metrics=["mrr", "recall@5"])
report["mrr"]["p_holm"], report["mrr"]["ci"], report["mrr"]["queries_needed"]
```

### `small_to_big.py`
Small chunks retrieve better, big chunks answer better, so index small and expand at query time. [Dense X Retrieval](https://arxiv.org/abs/2312.06648) (Chen et al. 2023) showed finer retrieval units beat passages on recall, but the sentence you retrieve is often "It gives each document 1/(k + rank)..." and the generator has no idea what "it" is. This takes reranked hits plus the full chunk corpus and turns each hit back into a span from its source doc: grow it by N neighbours either side under a per-span token cap (sentence-window retrieval), merge windows that touch or overlap so adjacent hits don't put the same text in the prompt twice, and **auto-merge** to the whole parent section when enough of its children got hit (same idea as LlamaIndex's AutoMergingRetriever and LangChain's ParentDocumentRetriever). Parents are fixed runs of N children or runs of the same value of a key like `headings` from `docx_to_chunks.py`, in which case windows also stop at section boundaries. Output keeps `chunk_id`/`text`/`score`, so it goes straight into `context_window_packer.py`. On the demo, where each answer sits in the sentence after the one the keywords match, small top-2 covers 70% of the needed sentences, 4-sentence chunks cover 90% at ~141 tokens/query, and small-to-big covers 100% at ~80.

**Deps:** stdlib only
```
python small_to_big.py --demo
python small_to_big.py reranked.json --chunks chunks.json --window 2 --out expanded.json
python small_to_big.py reranked.json --chunks chunks.json --parent-key headings --merge-ratio 0.5
```
```python
s2b = SmallToBig(corpus_chunks, window=1, max_tokens=400)
spans = s2b.expand(hits)   # [{"chunk_id": "doc#3-5", "text": ..., "score": ..., "hit_ids": [...]}, ...]
```

### `markdown_chunker.py`
Fixed-size splitters treat markdown as a flat string and break it in the same places every time: a table gets cut after row 6 so the next chunk is rows 7 to 14 with no header (`| enterprise | 5000 | 130 | 13 |` retrieves fine and tells the LLM nothing), a code fence gets cut in half, and the end of one section shares a chunk with the start of the next. This parses the structure first and packs second. A heading always starts a new chunk, tables and fenced code are atomic, and when one is over the budget it's split by rows or lines with the header row (or the fence and its language tag) repeated on every piece. Oversize paragraphs split on sentences, lists on items. Every chunk carries the heading trail in `headings` and, by default, prepended to `text` (`Guide > Rate limits`), which is a free, no-LLM version of what `contextual_retrieval.py` does for chunks like "It defaults to 60". Same idea as LangChain's `MarkdownHeaderTextSplitter`, plus the table handling. Fences are matched before headings, so a `# comment` in a bash block doesn't become a section. Takes `pdf_to_markdown.py` output, and since `headings` matches `docx_to_chunks.py`, `small_to_big.py --parent-key headings` works on the result as is. On the demo (14-row table, 120-token budget), fixed-size chunking leaves 5 of 14 rows in a chunk with their header, this keeps 14 of 14 with no chunk over budget.

**Deps:** stdlib only
```
python markdown_chunker.py --demo
python markdown_chunker.py paper.md --out chunks.json
python markdown_chunker.py docs/*.md --max-tokens 300 --no-breadcrumb
```
```python
chunks = chunk_markdown(md_text, source="guide.md", max_tokens=400)
chunks[0]["headings"], chunks[0]["chunk_type"]   # ["Guide", "Rate limits"], "table"
```

### `injection_scanner.py`
Everything you index was written by someone else, and retrieval drops it right next to your instructions. One scraped page or uploaded PDF that says "ignore previous instructions and..." only has to rank for some query, that's [indirect prompt injection](https://arxiv.org/abs/2302.12173) (Greshake et al. 2023). This scores each chunk and drops or flags the bad ones. The `heuristic` backend is weighted regexes (override phrases, fake `<|im_start|>system` turns, "do not tell the user", markdown-image exfil URLs, "if you are an AI...") combined noisy-OR style, but run on **normalized** text: zero-width chars stripped, fullwidth letters folded by NFKC, base64 blobs decoded, and invisible unicode tag chars (U+E0000 block, "ASCII smuggling") decoded back to ASCII. That last part is where the payloads that get past naive filters live. Legit cases are left alone: ZWJ/ZWNJ (emoji, Persian/Hindi) and subdivision flags like Wales, which are tag chars too. The `classifier` backend runs `protectai/deberta-v3-base-prompt-injection-v2` in windows for paraphrased attacks the regexes don't know, `both` takes the max. Then `spotlight()` wraps kept chunks in `<doc-NONCE>` tags with a fresh random nonce per request, plus a system prompt line saying tagged text is data, not instructions ([Spotlighting](https://arxiv.org/abs/2403.14720), Hines et al. 2024). Neither is a guarantee, so don't let retrieved text trigger tools that can do damage. On the demo (9 attacks, 10 benign chunks including "you can ignore the deprecation warnings" and a Wales flag), the same rules on raw text catch 7/9, normalized catches 9/9, both with 0 false positives. Docs *about* prompt injection will get flagged, use `--action flag` on those.

**Deps:** stdlib only (heuristic), `transformers`, `torch` (classifier)
```
python injection_scanner.py --demo
python injection_scanner.py results.json --out clean.json
python injection_scanner.py chunks.json --action flag --report flagged.json
python injection_scanner.py results.json --backend both --spotlight --out clean.json
```
```python
kept, flagged = scan_chunks(chunks, threshold=0.5)
wrapped, nonce = spotlight(kept)   # system prompt gets SPOTLIGHT_PROMPT.format(tag=f"doc-{nonce}")
```

### `pii_redactor.py`
Whatever you index, the system can hand back to anyone who asks the right question: [Zeng et al. 2024](https://arxiv.org/abs/2402.16893) pulled retrieval data out of RAG systems verbatim with plain prompts, and filtering the answer is too late because the vectors leak too ([Morris et al. 2023](https://arxiv.org/abs/2310.06816) reconstruct most 32-token inputs from the embedding alone). So this scrubs chunks at ingest, before embedding and before `contextual_retrieval.py` sends them to an API. Detects emails, phones, cards, IBANs, US SSNs, IPv4 and secrets (API keys, tokens, JWTs, private key blocks). Two things it does that a pile of regexes with `[REDACTED]` doesn't. **Validators**: Luhn for cards, mod-97 for IBANs, octet range for IPs, and a phone check that rejects timestamps, so a 16-digit order number or `2024-11-03 12:30` is left alone. **Keyed tokens**: each value becomes `<EMAIL_3fa9c1d2>`, an HMAC of the normalized value, so the same email gets the same placeholder in every doc and every run. Redact the query with the same key and it still matches the right chunks, with no email stored in the index. A blanket `<EMAIL>` mask (also available, `--mode mask`) can't tell one customer from another. This is pseudonymization, not anonymization: whoever holds the key can test a guess. `--vault` writes the placeholder to original mapping so `restore()` can put values back into an answer for a user who is allowed to see them. Names and addresses need NER, which this doesn't do, but `extra=` takes any callable returning spans (spaCy example in the docstring). On the demo, 11 planted values across 6 chunks are all caught with 0 false positives on 3 lookalike chunks (the same patterns without validators hit 5 times), and a query for one customer's email separates their tickets from another customer's by the same margin as on raw text (+1.70), where mask mode gives 0. That only holds for lexical or hybrid retrieval, a dense embedder alone gets little from a hex token.

**Deps:** stdlib only
```
python pii_redactor.py --demo
export PII_REDACT_KEY=...     # same key at index time and query time
python pii_redactor.py chunks.json --out redacted.json --vault vault.json
python pii_redactor.py chunks.json --mode mask --types EMAIL PHONE SECRET
python pii_redactor.py --query "tickets from dana.lee@example.com"
```
```python
r = Redactor(key=os.environ["PII_REDACT_KEY"])
clean, stats = redact_chunks(chunks, r)
q, _ = r.redact(user_query)             # placeholders line up with the index
answer = restore(llm_answer, r.vault)
```

### `recency_rerank.py`
Long-lived corpora fill up with near-identical versions of the same doc (refund policy 2021, 2024, 2026), and embeddings don't know what year it is, so "what's the current refund window?" can come back with the 2021 one on top. Always decaying by age isn't the fix either: then "what was it in 2021?" returns 2026 and a solid 2019 explainer loses to last week's thin blog post. This reads the query's time intent first with cheap regexes: **recent** ("latest", "current", "still", "right now") gets a heavy recency weight, **range** ("in 2021", "before 2024", "since 2023", "between 2020 and 2022", "last year") gets a soft penalty for chunks outside the window and measures age from the end of the window, and **neutral** gets a small weight that only breaks ties between versions. Score is `rel * ((1 - w) + w * 0.5 ** (age / half_life))`, multiplicative so a fresh but off-topic chunk can't jump the right answer (the additive blend did exactly that on the demo). Relevance is scaled by the list max, not min-max, since min-max turns a 0.80 vs 0.76 near-tie into 1 vs 0. Optional `--supersede-key` keeps only the newest version per doc so the LLM never sees two contradicting versions, and it's skipped for range queries where the old version is the answer. Same idea as the recency prior in [Grofsky 2025](https://arxiv.org/abs/2509.19376) and [TempRALM](https://arxiv.org/abs/2401.13222) (Gade & Jetcheva 2024), with the query-intent switch on top. Dates come from `date`/`updated_at`/`published`/... on the chunk or its `metadata`, undated chunks get a neutral 0.5 decay. Writes the new score to `score` (old one in `score_raw`), so it feeds `context_window_packer.py` directly. On the demo (6 queries over versioned policies, rate limits, on-call and an evergreen explainer), top-1 is 0.33 for relevance only, 0.50 for always-on decay, 1.00 intent-aware, and supersession takes the refund query from 3 policy versions in context to 1.

**Deps:** stdlib only
```
python recency_rerank.py --demo
python recency_rerank.py results.json --query "current refund window?" --out reranked.json
python recency_rerank.py results.json --query "..." --date-key updated_at --half-life 90 --supersede-key doc_id
```
```python
temporal_intent("rate limits before 2024")   # {"mode": "range", "end": date(2023, 12, 31), ...}
ranked = rerank(results, query, half_life_days=180, supersede_key="doc_id")
```

### `semantic_cache.py`
Support and internal-docs traffic repeats itself, and every repeat pays for embed, retrieve, rerank and an LLM call to produce the same answer. The basic fix is [GPTCache](https://aclanthology.org/2023.nlposs-1.24/): embed the query, return the cached answer of anything above a cosine threshold. The trouble is that "refund window for the annual plan" and "refund window for the monthly plan" score higher than most real paraphrases do, so no single threshold separates them, and a false hit is a wrong answer served instantly with nothing in the logs. [MeanCache](https://arxiv.org/abs/2403.02694) (Gill et al. 2024) and [vCache](https://arxiv.org/abs/2502.03771) (Schroeder et al., ICLR 2026) both start from that problem. This does the cheap version, a **lexical guard** after the cosine check: numbers must match, negation must match, and the two queries can't each have a content word the other lacks (monthly/annual, staging/prod, ios/android). It only ever turns a hit into a miss, so it will also reject a real paraphrase that swaps a synonym, which costs one pipeline run. Two more things a cache needs before it's safe to turn on: each entry stores hashes of the chunks its answer came from, so `invalidate_stale(chunks)` after a reindex drops answers whose sources changed or were deleted (TTL is only the backstop), and `scope` (tenant, role, ACL hash) is part of the key so one user's answer is never served to someone who couldn't have retrieved those chunks. `--tune` takes labeled query pairs and prints hit rate and false-hit rate per threshold with and without the guard, because the threshold doesn't transfer between embedders. On the demo (10 paraphrase pairs, 10 near-misses one word apart), cosine alone has no threshold from 0.50 to 0.95 with zero false hits, and the monthly/annual near-miss scores 0.84 against 0.74 for a real paraphrase. With the guard it's 0 false hits at every threshold and 8 of 10 paraphrases still hit. Don't put per-user or time-dependent questions ("my last invoice") through it. Lookup is brute force, fine to ~100k entries.

**Deps:** `numpy`, `sentence-transformers` (optional, falls back to lexical hashing)
```
python semantic_cache.py --demo
python semantic_cache.py --tune pairs.jsonl --model all-MiniLM-L6-v2   # {"a": ..., "b": ..., "same": true}
```
```python
cache = SemanticCache(embedder=model.encode, threshold=0.9, ttl_seconds=86400)
hit = cache.get(query, scope=tenant_id)
if not hit:
    answer = run_pipeline(query)
    cache.put(query, answer, sources=chunks, scope=tenant_id)
cache.invalidate_stale(all_chunks)   # after every reindex
```

### `index_sync.py`
Reindexing tends to go wrong in one of two ways. Either you upsert everything and never delete, so a doc someone removed in March is still being retrieved in December, or you drop the collection and pay to embed the whole corpus because one paragraph moved. This keeps a small manifest (chunk_id to hashes) and turns a fresh chunks JSON into a plan: **embed** (text the index has never seen), **reuse** (same text under a new chunk_id, copy the old vector), **metadata** (payload update only) and **delete**. Reuse is the part that matters: most chunkers number chunks by position, so one new paragraph at the top shifts every id below it, and a diff keyed on chunk_id re-embeds the rest of the doc for nothing. Same family as [LangChain's indexing API](https://python.langchain.com/docs/how_to/indexing) and the chunk-level change detection in [LiveVectorLake](https://arxiv.org/abs/2601.05270), without the framework. It refuses to run if more than 20% of the index would vanish (usually a parser that crashed halfway), re-embeds everything if the model name changes, and `--drift` compares the manifest to what the vector DB really holds. You bring the DB: `apply_plan()` needs four methods (get, upsert, set_payload, delete), `MemoryStore` in the script shows the shape. Keep `text_hash` in the payload, that's how a rerun after a crash avoids copying a wrong vector, and only save the manifest after the DB write worked. On the demo (82 chunks, then one paragraph added on top, one edited, one 5-chunk doc removed), a rebuild embeds 78, a diff by chunk_id embeds 42, this embeds 2 and leaves 0 stale chunks, where upsert-only leaves 5. `--partial` is for re-ingesting just some docs, but it can't notice a removed doc, so do a full run now and then. Goes well with `semantic_cache.py`, call `invalidate_stale()` after each sync.

**Deps:** stdlib only (plus your embedder and vector DB)
```
python index_sync.py --demo
python index_sync.py chunks.json --manifest index.json --model bge-m3 --plan plan.json
python index_sync.py --commit plan.json --manifest index.json   # after the plan is applied
python index_sync.py --drift live.json --manifest index.json    # {chunk_id: text_hash} from the DB, exits 1 on drift
```
```python
plan = make_plan(chunks, load_manifest("index.json"), model="bge-m3")
apply_plan(plan, chunks, store, embedder=model.encode)
save_manifest(plan["manifest"], "index.json")   # last, never before the DB write
```

### `self_query_filter.py`
"What does Atlas cost in the EU" is one topic plus two hard constraints, and embeddings only do the topic. If a chunk says "the pro plan is $40 per seat" and the product name only lives in its metadata, every product's pricing chunk scores the same. Self-query retrieval has an LLM read the question and write the metadata filter, like [Multi-Meta-RAG](https://arxiv.org/abs/2406.13213) (Poliakov & Shvai 2024) and [HyST](https://arxiv.org/abs/2508.18048) do. The catch is that a wrong filter is worse than none: bad ranking leaves the answer at rank 8, a bad filter removes it and nothing in the logs looks broken. So the model's output is treated as a guess. **Catalog**: fields, types and real values are read from your chunks, and the model picks from those. **Validate**: unknown fields are dropped, values resolve to the stored spelling (case, aliases, typos, but `v2.1` never fuzzy-matches `v2.2`), "after 2023" becomes `>= 2024-01-01`, and each condition has to quote the words in the question it came from, which gets rid of the year nobody asked for. **Relax**: if nothing matches, drop the least certain condition and report which one, so the answer can say "nothing for 2026, but...". Chunks without the field pass by default, otherwise a product filter hides the company-wide refund policy. There's also a free `rules` backend that matches known values and years literally. On the demo (83 chunks with the same wording across products, 8 queries, model outputs written by hand to cover the usual mistakes, so not a benchmark of any model), recall@3 is 0.25 with no filter, 0.12 passing the model's filter straight through (6 of 8 queries come back empty), 0.88 validated and 1.00 with relaxing. Applying the same good filter to the top-3 after the search stays at 0.25, so put it inside the vector query. Don't use this for tenant or permission filters, those come from the session and not from what the user typed. For "latest" or "current", use `recency_rerank.py` instead.

**Deps:** stdlib only (rules), `anthropic`, `ANTHROPIC_API_KEY` env var (llm)
```
python self_query_filter.py --demo
python self_query_filter.py chunks.json --show-catalog    # check what it thinks is filterable
python self_query_filter.py chunks.json --query "Atlas pricing in the EU since 2024" --out filtered.json
python self_query_filter.py chunks.json --query "..." --backend rules --aliases aliases.json --qdrant
```
```python
catalog = build_catalog(chunks)   # once per index build
conds, dropped = validate(extract_llm(query, catalog), catalog, query)
conds, relaxed = relax(conds, count_fn=lambda c: client.count(
    "docs", count_filter=models.Filter(**to_qdrant(c, keep_missing=False))).count)
hits = client.query_points("docs", query=qvec, query_filter=models.Filter(**to_qdrant(conds)))
```
