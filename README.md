# Mean-Surplus Crossing: data and code

This repository accompanies the paper *Mean-Surplus Crossing: Training-Free Adaptive Context Selection for Retrieval-Augmented Generation*.
It contains the MSC implementation and the per-query data needed to reproduce the retrieval results (Tables 7–8, Figures 3–4 and A.1) and the generation results (Table 9, Figure 5). All results use an initial pool of N = 50 candidates retrieved with BAAI/bge-large-en-v1.5.

## Contents

| Path | Content | Paper |
|---|---|---|
| `msc.py` | MSC implementation (NumPy only), following Algorithm 1 | Section 3 |
| `retrieval/<dataset>_top50.npz` | Top-50 candidates for every evaluation query | Tables 7–8, Figures 3–4, A.1 |
| `cutoffs/<dataset>_N50.csv` | Per-query cutoffs of the five compared methods | Tables 7–9 |
| `generation/<dataset>/<method>.jsonl` | Per-query generator outputs with EM and F1 | Table 9, Figure 5 |

Datasets: `nq` (BEIR NQ test, 3,452 queries), `hotpotqa` (BEIR HotpotQA test, 7,405), `musique` (MuSiQue answerable dev, 2,417; corpus of 21,100 unique passages), `multihoprag` (MultiHop-RAG non-null queries, 2,255; 256-token chunks with a 20-token overlap).
Methods: `fixed_top50`, `adaptive_k`, `taa_k`, `car`, `msc`.

### `retrieval/<dataset>_top50.npz`
Arrays are aligned by row (one row per query) and by column (rank 1–50).

| Key | Shape | Meaning |
|---|---|---|
| `query_ids` | (Q,) | Query identifier (BEIR / MuSiQue ids; `qNNNNNN` = 1-based MultiHop-RAG query index) |
| `passage_ids` | (Q, 50) | Corpus id of each ranked candidate (MultiHop-RAG: SHA-256 chunk id) |
| `scores` | (Q, 50) | Query–passage similarity score, sorted in descending order |
| `relevant` | (Q, 50) | 1 if the candidate is an annotated relevant passage |
| `n_relevant` | (Q,) | Number of annotated relevant passages (MultiHop-RAG: gold evidence units) |
| `evidence_bitmask` | (Q, 50) | MultiHop-RAG only: bit j is set if the chunk covers gold evidence unit j |

### `cutoffs/<dataset>_N50.csv`
One row per query: `query_id` and the number of top-ranked candidates each method retains.

### `generation/<dataset>/<method>.jsonl`
One JSON object per query: `query_id`, `cutoff`, `gold_answers`, `prediction`, `em`, `f1`, the generator (`google/gemma-3-27b-it` via DeepInfra) and token counts. Inside these files MSC is labelled `mean_surplus`. NQ generation uses the 2,255 queries aligned with NQ-Open. Prompts are given in Appendix B of the paper.

## Usage

```python
import numpy as np
from msc import msc_cutoffs

z = np.load("retrieval/nq_top50.npz")
k = msc_cutoffs(z["scores"])                      # reproduces the msc column of cutoffs/nq_N50.csv
keep = np.arange(50)[None, :] < k[:, None]
hit_rate = ((z["relevant"] * keep).sum(1) > 0).mean()
context_recall = ((z["relevant"] * keep).sum(1) / z["n_relevant"]).mean()
```

Metric definitions follow Section 4.3. For MultiHop-RAG, Context Recall counts the gold evidence units covered by the union of `evidence_bitmask` over the retained chunks, so repeated coverage of a unit is counted once. TIF Count is the number of queries with at least one relevant candidate in the pool and none among the retained candidates.

## Source data

The original datasets are not redistributed. They are available from their providers: BEIR (NQ, HotpotQA), NQ-Open, HotpotQA, MuSiQue and MultiHop-RAG; see the paper's references. Their licences apply to the identifiers and labels derived from them.
