# Patent Search Engine

Hybrid retrieval over 640 vehicle patent applications (2024 to present). Natural
language queries, metadata filters, and a two phase retrieve then re-rank
pipeline, with benchmarks that measure where the time actually goes.

The corpus is 640 patent applications across 64 weekly JSON batches, committed so
the project runs out of the box.

---

## The finding

The obvious optimisation does not work, and the benchmarks show exactly why.

Metadata filters do not make search faster. They make it more relevant. Those are
different outcomes controlled by different knobs, and assuming otherwise sends you
tuning the wrong one.

Measured on 10 December 2026, M-series MacBook Air, Python 3.13 with torch 2.15,
numpy 2.5 and transformers 5.27. Re-run the scripts below to reproduce.

**Phase 1, bi-encoder only.** `profile_breakdown.py` decomposes a single search:

| Step | Median |
| --- | --- |
| Encode the query (fixed, any pool size) | 6.022 ms |
| BM25 scoring over the full corpus | 0.647 ms |
| Embedding cosine over the full corpus | 0.005 ms |
| Filter loop over all 640 patents | 0.101 ms |

Encoding the query costs about 9 times what it costs to score every document in
the corpus, and it is paid in full on every search whatever the pool size. A full
unfiltered search takes 7.45 ms; filtering down to 268 patents takes 6.15 ms. The
filter cannot save more than the 0.65 ms of scoring work that exists, and it adds
0.1 ms of its own to do so.

**Phase 2, with the cross-encoder.** Re-ranking dominates, and filtering still does
not reduce it. The cross-encoder scores exactly `retrieve_k` documents, 50 by
default, no matter how large the candidate pool is. A filter changes which
documents are eligible, not how many reach the expensive phase.

`rerank_depth.py` isolates the two levers.

| Lever | Setup | Result |
| --- | --- | --- |
| `retrieve_k` | no filter, pool fixed at 640 | linear, about 10.5 ms per document re-ranked: 10 docs 96 ms, 25 docs 277 ms, 50 docs 525 ms, 100 docs 1072 ms, 200 docs 2185 ms |
| metadata filter | `retrieve_k` fixed at 50 | flat across pools of 640, 318 and 298: 511, 517 and 513 ms |

**Conclusion.** The metadata filter is a relevance lever. `retrieve_k` is the
latency lever. At a much larger corpus, or if phase 1 retrieval itself became the
bottleneck, filtering would start to matter, which is the point of measuring
rather than assuming.

### A measurement artifact worth recording

On a cold process the first scenario `benchmark.py` measures absorbs torch warm-up
that a single warm-up call does not finish settling. On the first run the
unfiltered search reported 17.85 ms against 7.4 ms filtered, which reads as
filtering giving a 2.41x speedup.

That contradicted `profile_breakdown.py`, which says the entire scoring step costs
0.65 ms, so no filter can save 10 ms. Re-running on a warm process put the
unfiltered figure at 7.45 ms and the apparent speedup disappeared.

Run `benchmark.py` twice and use the second run. The first number was the
flattering one and it was wrong.

---

## How it works

### Scoring

Every patent is scored two ways and the scores are blended.

**BM25**, implemented directly in `search.py` with no library. Standard Okapi, k1
1.5 and b 0.75. Keyword relevance from exact term overlap. Written by hand because
it is about 40 lines and every scoring decision should be explainable.

**Semantic**, a sentence-transformer bi-encoder (`all-MiniLM-L6-v2`) with cosine
similarity over pre-computed document embeddings. Catches meaning the keywords
miss, so a query for *airless* reaches a patent that says *non-pneumatic*.

`alpha` controls the blend, 1.0 pure semantic, 0.0 pure keyword, 0.5 by default.
Both score sets are min-max normalised so they are comparable before blending.

### Two phase re-ranking

Phase 1 is fast. The hybrid score keeps the top `retrieve_k` candidates.

Phase 2 is precise. A cross-encoder (`ms-marco-MiniLM-L-6-v2`) re-scores those
`retrieve_k` query and document pairs and returns the top `k`.

The distinction that drives the architecture: a bi-encoder embeds query and
document separately, which is why document embeddings can be computed once at
startup. A cross-encoder reads the query and document together, which is more
accurate and much slower, because nothing can be precomputed. So it only ever
sees a shortlist.

### Filters

Filters run first and shrink the candidate pool. Classification prefix
(`B60B` for wheels), title substring, abstract substring, or exact title match.

---

## Data quality

All 640 patents have complete fields. One real problem: some claims strings are
garbled by XML parsing, producing orphaned reference numerals and fragments like
`( the winding mechanism ( the baffle` with unbalanced parentheses.

Measured precisely, genuine corruption affects 35 of the 640. The signature is a
duplicated `( the` fragment, or two or more unclosed parentheses. Single spaced
numerals like `( 1 )` are normal patent notation rather than damage, so they are
deliberately not flagged.

**The decision was to flag, never alter.** The loader tags each patent with
`has_garbled_claims` and the CLI surfaces it in results. Claim text is not
repaired, because silently rewriting legal claim language risks fabricating
content that was never in the source, which is the wrong failure mode for patent
data. Malformed claims stay indexed and searchable and the flag lets the reader
judge. Empty paragraphs in `detailed_description` are dropped as pure noise.

---

## Running it

```bash
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
python3 -m pip install -r requirements.txt
```

The first run downloads two models, roughly 90 MB each.

```bash
python loader.py             # loads 640 patents, reports the garble flags
python cli.py                # interactive search
python benchmark.py          # filter timing, acts 1 to 3
python profile_breakdown.py  # where a single search spends its time
python rerank_depth.py       # retrieve_k vs filter, the two levers
```

### Using the CLI

```
search> airless tire --class B60C
search> wheel --class B60B --k 5
search> robot mobility --alpha 0.7
search> --exact "NON-PNEUMATIC TIRE"
```

Flags: `--class PREFIX`, `--title WORD`, `--abstract WORD`, `--exact "TITLE"`,
`--alpha 0.0-1.0`, `--k N`. Type `help` or `quit`.

---

## Files

| File | Purpose |
| --- | --- |
| `loader.py` | Reads the 640 patents, flags garbled claims, drops empty paragraphs. Never modifies source data. |
| `search.py` | The engine. BM25, semantic scoring, the hybrid blend, metadata filters, two phase cross-encoder re-ranking. |
| `cli.py` | Interactive command line interface. |
| `benchmark.py` | Filter timing analysis. |
| `profile_breakdown.py` | Decomposes single search latency. |
| `rerank_depth.py` | Isolates `retrieve_k` against the filter as the latency lever. |
| `data/patent_data_small/` | The 64 JSON batches. |

---

## Design choices

**BM25 by hand, not imported.** About 40 lines, and worth owning every scoring
decision rather than treating ranking as a black box.

**Flag, do not fix.** Conservative is correct for legal text.

**Models injected into the engine constructor.** Search logic stays testable with
lightweight stubs, without loading heavy models.

**Embeddings over title and abstract, BM25 over the full text.** The bi-encoder
has a short input limit, so embedding full patent text would be truncated anyway,
and the abstract is already a dense summary of the invention. BM25 has no such
limit and benefits from the claims and description.

**CLI first.** A terminal interface was enough, so the time went into the
benchmarks rather than a web UI.

**Measured before concluding.** The efficiency section reports what the benchmarks
actually show, including the result that disproved the assumption the work started
from.

---

## What I would change next

**Score normalisation.** Min-max normalisation is per query, so the top result
always scores 1.0 whether or not anything in the corpus actually matches.
Reciprocal rank fusion would merge the two rankings without depending on score
scale at all.

**The filter loop.** `_candidate_indices` walks all 640 patents in Python on every
search. Fine here, measurably so, but at a larger corpus it becomes an inverted
index on classification prefix instead.

**BM25 scoring loop.** Same shape of problem. A sparse matrix multiplication would
replace the per document Python loop once the corpus is large enough for it to
matter.
