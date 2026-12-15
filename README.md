<div align="center">

# SemEval-2027 RETECO: conversational retrieval

**For each turn of a multi-turn conversation, find the passages that answer it. Hybrid retrieval, a fine-tuned
cross-encoder and a reasoning LLM: dev nDCG@10 0.322 → 0.553 without gold answers.**

[![CI](https://github.com/partum55/SemEval-RETECO/actions/workflows/ci.yml/badge.svg)](https://github.com/partum55/SemEval-RETECO/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.12-1f2328?style=flat-square)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-1f2328?style=flat-square)](LICENSE)

<p>
  <a href="#the-pipeline">Pipeline</a> •
  <a href="#results">Results</a> •
  <a href="#conclusions">Conclusions</a> •
  <a href="#quick-start-the-final-system-on-any-split">Quick start</a> •
  <a href="#getting-started">Reproduce</a> •
  <a href="#project-structure">Structure</a>
</p>

</div>

---

| system (dev, earlier questions only) | nDCG@10 | Δ vs previous row, 95% CI |
|---|---|---|
| bge-base, unadapted | 0.322 | — |
| + hybrid with BM25 (weighted RRF) | 0.353 | +0.030 [+0.014, +0.047] |
| + bge-reranker-v2-m3, unadapted | 0.400 | +0.048 [+0.029, +0.067] |
| + fine-tuning the re-ranker | 0.519 | +0.119 [+0.098, +0.140] |
| **+ ReasonRank-7B on the top 20** | **0.553** | +0.034 [+0.015, +0.053] |

UCU "Artificial Intelligence" course project on [SemEval-2027 RETECO](https://github.com/DataScienceUIBK/RETECO),
Track 2 (RECOR data).

A user asks a series of related questions. For every question (a turn) we must find the documents that help to
answer it. The hard part is that later questions depend on earlier ones. "Is it really that easy for dirt to get in if
there's oil on those parts?" only makes sense if you know the conversation was about lubricating drone motors.

What is in this repository:

- **First stage:** BM25 (the official settings) and two pre-trained dense retrievers (MiniLM, bge-base) with FAISS,
  fused into a hybrid by weighted reciprocal rank fusion.
- **Re-ranking:** cross-encoders (unadapted and fine-tuned on the training conversations) and a reasoning LLM
  (ReasonRank-7B) over the top 20.
- **Evaluation:** matches the official scorer; every claim is a paired bootstrap over conversations with a 95% CI.
- **Studies:** how to give the conversation history to each model, context length, error analysis.

## Team

<table>
<tr>
<td align="center" valign="top" width="33%">
<img src="https://github.com/DarynaHoretska.png?size=120" width="90" alt="Daryna Horetska"><br>
<b>Daryna Horetska</b><br>
<a href="https://github.com/DarynaHoretska">@DarynaHoretska</a>
<div align="left">
<ul>
<li>data loading &amp; EDA</li>
<li>document encoding, FAISS search</li>
<li>cross-encoder re-ranker experiments</li>
</ul>
</div>
</td>
<td align="center" valign="top" width="33%">
<img src="https://github.com/partum55.png?size=120" width="90" alt="Nazar Mykhailyshchuk"><br>
<b>Nazar Mykhailyshchuk</b><br>
<a href="https://github.com/partum55">@partum55</a>
<div align="left">
<ul>
<li>query building, BM25 baseline</li>
<li>evaluation, official scorer check</li>
<li>hybrid fusion, fine-tuned m3, ReasonRank, CI</li>
</ul>
</div>
</td>
<td align="center" valign="top" width="33%">
<img src="https://github.com/darynaantoniuk.png?size=120" width="90" alt="Daryna Antoniuk"><br>
<b>Daryna Antoniuk</b><br>
<a href="https://github.com/darynaantoniuk">@darynaantoniuk</a>
<div align="left">
<ul>
<li>dense runs &amp; grid searches</li>
<li>context length, tables, error analysis</li>
<li>re-ranker fine-tuning</li>
</ul>
</div>
</td>
</tr>
</table>

Mentors: Marta Sumyk, Oleksandr Kosovan.

## The data

| | |
|---|---|
| domains | 11: biology, drones, earth_science, economics, hardware, law, medicalsciences, politics, psychology, robotics, sustainable_living |
| documents | 507,141 (each domain has its own collection, shared by train and dev) |
| conversations / turns | 707 / 2,971 (train 2,113, dev 858) |
| turns by depth T1 / T2 / T3 / T4 / T5+ | train 496 / 496 / 496 / 290 / 335, dev 211 / 211 / 211 / 121 / 104 |

Each turn has a list of relevant ("gold") documents. A turn id looks like `ex_3025_turn_2` and is unique only inside
its domain. Data exploration: [`results/eda/`](results/eda/), [turns per depth](results/figures/turn_depth.png),
[long queries per depth](results/figures/query_length.png).

## The pipeline

```
data (documents, conversations, relevance labels)
   │
   ▼
query text for each turn          the same text for every retriever
   │
   ├──► BM25 (keyword matching)
   └──► dense model: query → vector → FAISS finds the closest document vectors
   │
   ▼
top 100 documents per turn        saved in the official run format
   │
   ▼
hybrid: BM25 + bge-base by weighted reciprocal rank fusion (Recall@100 0.808 → 0.850)
   │
   ▼
re-ranker: fine-tuned bge-reranker-v2-m3 reads (query, document) pairs of the top 100
   │
   ▼
ReasonRank-7B re-orders the top 20; fused 50/50 with the re-ranker → final ranking
   │
   ▼
scores per turn → averages per domain → average over the 11 domains → tables, tests, figures
```

1. **Load the data** for a domain.
2. **Build the query.** Three versions, for every retriever:
   - **current**: only the current question;
   - **q-only**: the question plus the earlier questions of the conversation;
   - **history**: the question plus the earlier questions and their answers. This is how the official baseline
     uses the history, but these answers are the dataset's gold answers, which a real system would not have.
     So q-only is the realistic setting, and we always report both.
3. **Search.** Each retriever returns the 100 best documents; the hybrid fuses BM25 and bge-base.
4. **Re-rank** the hybrid list: a cross-encoder scores every (query, document) pair, then the LLM re-orders the
   top 20.
5. **Score** every turn and average.

## Models

| Model | Size | Reads up to | Why we use it |
|---|---|---|---|
| all-MiniLM-L6-v2 | 22M parameters | 256 tokens | small, fast, a standard first dense model |
| bge-base-en-v1.5 | 110M parameters | 512 tokens | strong retrieval model for its size, made for search queries, reads longer queries |
| bge-reranker-v2-m3 | 568M parameters | 512 tokens per pair | cross-encoder re-ranker; the only unadapted one we tried that beats its candidates when the query has history |
| bge-reranker-base, fine-tuned | 278M parameters | 512 tokens per pair | cross-encoder fine-tuned on train with hard negatives from our own top 100 |
| bge-reranker-v2-m3, fine-tuned | 568M parameters | 1024 tokens per pair | the same idea on the larger re-ranker (hard negatives from the hybrid top 100, 2 epochs) |
| ReasonRank-7B | 7B parameters | 20 passages per prompt | reasoning LLM: thinks, then answers with an order of the top 20 |

The retrievers and the unadapted re-rankers are used as they are, without training. Documents were
encoded once; at search time only the query is encoded and FAISS returns the closest documents.

## How we measure

- **nDCG@10** is the official metric: are the relevant documents near the top of the first 10?
- Extra metrics: **MAP@10**, **Recall@10**, **Recall@100** (how many relevant documents are anywhere in the top
  100; a re-ranker can only work with those) and **MRR** (how early the first relevant document appears).
- **Macro average**: average each domain first, then average the 11 domains, so each domain counts the same.
  This is the leaderboard rule.
- Results are also split **by turn depth** (T1 … T5+) and **by domain**.
- **Settings are chosen on train and reported on dev**, so the dev numbers are not tuned to dev. The exception is
  the last re-ranking step: fine-tuned re-rankers and ReasonRank have no usable train scores and were compared on dev
  (see Limitations).
- "A is better than B" is checked with a **paired bootstrap over whole conversations** (95% confidence intervals,
  CI). If the CI includes 0, we call it a tie.
- **BM25 matches the organizers:** with their settings (k1 = 0.9, b = 0.4, same tokenizer and stemmer) dev is 0.1819
  vs the official 0.1827 for the current turn, and 0.4377 vs 0.4379 with history (ties are ordered differently).
- `scripts/check_official.py` runs the official format checker and scorer on all 330 first-stage run files: all are valid and
  the official nDCG@10 matches ours.

## Results

Dev split, macro average over the 11 domains. Grid-selected rows appear only where a settings search on train
picked something other than the default. "—" in the train column: the system was run on dev only.

<!-- main-table -->
| query | retriever | dev nDCG@10 | dev MAP@10 | dev Recall@10 | dev Recall@100 | dev MRR | train nDCG@10 |
|---|---|---|---|---|---|---|---|
| current | BM25 | 0.1819 | 0.1353 | 0.2782 | 0.5551 | 0.1844 | 0.1846 |
| current | BM25, grid-selected | 0.1936 | 0.1472 | 0.2890 | 0.5705 | 0.1967 | 0.1955 |
| current | MiniLM | 0.1837 | 0.1344 | 0.2723 | 0.5934 | 0.2004 | 0.1998 |
| current | bge-base | 0.2353 | 0.1778 | 0.3410 | 0.6612 | 0.2515 | 0.2572 |
| q-only | BM25 | 0.2921 | 0.2273 | 0.4205 | 0.7302 | 0.2944 | 0.2993 |
| q-only | BM25, grid-selected | 0.3015 | 0.2376 | 0.4275 | 0.7390 | 0.3036 | 0.3091 |
| q-only | MiniLM | 0.2913 | 0.2172 | 0.4195 | 0.7574 | 0.3130 | 0.3164 |
| q-only | bge-base | 0.3222 | 0.2410 | 0.4765 | 0.8076 | 0.3271 | 0.3640 |
| q-only | BM25 + bge-base (RRF) | 0.3525 | 0.2689 | 0.5171 | 0.8503 | 0.3512 | 0.3852 |
| q-only | hybrid → m3 re-ranker | 0.4000 | 0.3109 | 0.5605 | 0.8503 | 0.4147 | — |
| q-only | hybrid → fine-tuned bge-reranker-base | 0.4930 | 0.4017 | 0.6507 | 0.8503 | 0.5121 | — |
| q-only | hybrid → fine-tuned m3 | 0.5194 | 0.4254 | 0.6831 | 0.8503 | 0.5320 | — |
| q-only | hybrid → fine-tuned m3 + ReasonRank-7B (top 20) | 0.5532 | 0.4644 | 0.6987 | 0.8503 | 0.5749 | — |
| history (gold answers) | BM25 | 0.4377 | 0.3610 | 0.5639 | 0.8240 | 0.4613 | 0.4543 |
| history (gold answers) | BM25, grid-selected | 0.4330 | 0.3532 | 0.5647 | 0.8326 | 0.4583 | 0.4573 |
| history (gold answers) | MiniLM | 0.3413 | 0.2583 | 0.4852 | 0.8014 | 0.3598 | 0.3735 |
| history (gold answers) | MiniLM, grid-selected | 0.3474 | 0.2659 | 0.4865 | 0.8069 | 0.3697 | 0.3840 |
| history (gold answers) | bge-base | 0.3862 | 0.3006 | 0.5398 | 0.8542 | 0.3950 | 0.4413 |
| history (gold answers) | bge-base, grid-selected | 0.3874 | 0.3020 | 0.5407 | 0.8526 | 0.3961 | 0.4439 |
| history (gold answers) | BM25 + bge-base (RRF) | 0.4551 | 0.3593 | 0.6362 | 0.9032 | 0.4583 | 0.4949 |
| history (gold answers) | hybrid → m3 re-ranker | 0.4557 | 0.3588 | 0.6350 | 0.9032 | 0.4632 | — |
<!-- /main-table -->

![nDCG@10 by turn depth](results/figures/ndcg_by_depth.png)

More: [all tables](results/tables/) (by depth, by domain, comparisons, context length, error types),
[BM25 settings search](results/bm25/grid.md), [dense settings search](results/dense_grid/),
[context-length figure](results/figures/context_length.png), [re-ranker experiments](results/rerank/experiments.md),
[re-ranker latency](results/rerank/latency.md), [fine-tuning](results/finetune/report.md),
[stage-3 prototype](results/rerank/prototype/report.md) (more re-rankers and query rewriting, on its own candidates).

## Conclusions

1. **The conversation history helps the most.** For bge-base, adding the earlier questions gives +0.087 nDCG@10,
   and adding the gold answers on top another +0.064. For BM25: +0.110 and +0.146. Keeping only the last 1 or 2
   turns was always worse, so even old turns are useful. With history, a query shares about 24 words with its
   gold documents, against about 4 for the question alone (EDA).
2. **Dense vs BM25 depends on the query.** On the question alone bge-base wins by +0.053 (CI above 0); with the
   earlier questions it is a tie (+0.030, CI includes 0); with the gold-answer history BM25 wins by 0.051 (CI
   below 0). A long history is a good bag of words for BM25, while a dense model has to squeeze it into one vector.
   bge-base beats MiniLM in every case (+0.03 to +0.05, CIs above 0).
3. **Dense models find the right documents but rank them badly.** bge-base has more relevant documents in its
   top 100 than BM25 in every row (Recall@100, e.g. 0.808 vs 0.730 with earlier questions, 0.854 vs 0.824 with
   history), even where its nDCG@10 is lower.
4. **Long queries: reading more helps, reordering does not.** MiniLM cuts queries after 256 tokens, which happens
   to almost every history query from turn 4 on. Letting it read 512 tokens helps (+0.024 on turns 4 and 5+, CI
   above 0). Putting the newest turns first, so the oldest are cut instead (the fix planned in the proposal), does
   not help either model (CIs include 0).
5. **Tuning changes little.** Searching over query settings and BM25 settings on train gave no clear gains on dev,
   except a lower b for BM25 on short queries (+0.009 for q-only, CI above 0). The bge-base instruction prefix
   matters: without it, train scores drop by 0.03–0.06.
6. **What still fails.** 106 of 858 dev turns (12%) get nDCG@10 = 0 from all nine systems. In 30 sampled failures
   the most common reasons are the right page but the wrong passage (8) and unclear references such as
   "those pores" (8), then wrong wording (4), questions that need reasoning (4), topic changes (3) and doubtful
   gold labels (3) ([error types](results/tables/error_types.md)).
7. **Fusion and re-ranking pay off without gold answers.** With earlier questions only, the BM25 + bge-base hybrid
   beats bge-base by +0.030 (CI above 0), and the m3 re-ranker over the hybrid reaches 0.4000: +0.078 over bge-base
   and +0.048 over its own candidates (CIs above 0), at about 0.8 s per turn on a T4. With the gold-answer history
   the hybrid already gets 0.4551 and the re-ranker adds nothing (+0.001).
8. **Fine-tuning the re-ranker gives the biggest gain.** bge-reranker-base unadapted makes the ranking worse (0.283
   vs 0.322 for bge-base); fine-tuned on train with hard negatives it reaches 0.438, and over the hybrid with RRF
   0.493: +0.093 over the unadapted m3 system (CI [+0.069, +0.116]). It reads all earlier questions, which helps
   most on the deepest turns (T5+ 0.551 vs 0.306). The choice between the two used dev, seen once for both.
9. **A bigger fine-tuned re-ranker and a reasoning LLM add more.** Fine-tuned m3 over the hybrid reaches 0.519
   (+0.026 over the fine-tuned base, CI above 0). ReasonRank-7B re-ordering its top 20, mixed 50/50 with it, reaches
   **0.553** (+0.034, CI above 0) and turns 30 of the 106 turns that every midterm system missed into hits. The mix
   weight was fixed, not tuned: ReasonRank was run on dev only, as a 7B LLM on 2,113 train turns costs too much.

## Limitations

- **Gold answers.** The `history` query contains the gold answers of earlier turns. The official docs do not say if
  the hidden test set will include them, so q-only is our realistic number until we know.
- **Small groups of deep turns.** Dev has only 104 turns at depth 5+, and some domains have 1–3 of them. Numbers
  for T4 and T5+ are noisy.
- **Many comparisons.** We report about 30 confidence intervals without correcting for multiple tests, so one of
  them could exclude 0 by chance. Our conclusions rest on the large effects.
- **Cut documents.** MiniLM reads only the first 256 tokens of a document; in drones, hardware, law,
  medicalsciences and politics 22–40% of documents are longer.
- **Top 100 only.** Runs keep 100 documents per turn (the official baseline keeps 1000). This does not change
  nDCG@10 or Recall@100. MRR is computed over these 100.
- **Small error sample.** 30 turns show which kinds of errors exist, not how often each happens.
- **Re-rankers picked on dev.** The fine-tuned re-rankers and ReasonRank were compared on dev, seen once each; their
  train scores are not usable (the fine-tuned models trained on most of train, ReasonRank was not run on it).
- **Cost.** ReasonRank needs a 7B LLM on a large GPU; `predict.py` stops at the fine-tuned m3 (0.519).

## Next steps

- ReasonRank with a sliding window over the top 100, as in its paper (about 9 times the cost).
- A larger error analysis: label the 106 turns every midterm system misses (`results/error_analysis/zero_turns/`,
  20 of them by two annotators, to measure agreement).

## Getting started

### What you need

- [uv](https://docs.astral.sh/uv/), which installs Python 3.12 and all packages for you.
  Windows: `powershell -c "irm https://astral.sh/uv/install.ps1 | iex"`. macOS/Linux: see the uv website.
- About 2 GB of disk space: the data is ~0.3 GB, the document vectors ~1.2 GB.
- A Hugging Face account in the `reteco-team` organisation with a read token, to download the shared
  document vectors. Only needed for the dense (MiniLM, bge-base) parts.
- A GPU is optional. With an NVIDIA GPU (Windows gets the CUDA build of torch automatically) or an Apple Silicon
  Mac, the dense steps take minutes. On a CPU everything still runs, just slower. BM25 runs on the CPU anyway.
- On macOS, torch and faiss in one process can crash. Run with
  `OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE TOKENIZERS_PARALLELISM=false`.

### Setup

```bash
git clone https://github.com/partum55/SemEval-RETECO.git
cd SemEval-RETECO
uv sync
uv run hf download DataScience-UIBK/RETECO-SemEval2027 --repo-type dataset --include "track2_recor/*" --local-dir data/reteco
uv run hf auth login
uv run hf download reteco-team/reteco-embeddings --repo-type dataset --local-dir data/emb
uv run pytest
```

`uv run pytest` runs 118 tests; the ones that need the data or the vectors are skipped if those are not downloaded.
The document vectors were made once with `scripts/encode_corpus.py` and shared, so there is no need to encode
507k documents again.

### Quick start: the final system on any split

```bash
uv run python scripts/predict.py --split dev     # hybrid -> fine-tuned m3 -> RRF; prints dev nDCG@10 0.5194
```

It writes `results/predict/<split>/<domain>.run` in the official run format. Only earlier questions are used, so
it runs on the test split as it is. The fine-tuned model is the private `reteco-team/reranker-m3-ft`
(`uv run hf auth login` first); a GPU is recommended (~2 min on an H100).

### Reproduce everything

Run everything from the repo root. A single dense run, for example:

```bash
uv run python scripts/run_dense.py --model bge-base --variants current qonly history
```

It prints the scores and saves the results. To reproduce every number in this README, run these in order
(times for a laptop with a GTX 1650):

<details>
<summary>Show all commands</summary>

```bash
uv run python scripts/eda.py                 # data statistics and two EDA figures
uv run python scripts/bm25_baseline.py       # ~4 min: BM25 with the official settings
uv run python scripts/bm25_grid.py           # ~1 h on CPU: BM25 settings search

uv run python scripts/run_dense.py --model minilm   --variants current qonly history     # dense baselines
uv run python scripts/run_dense.py --model bge-base --variants current qonly history
uv run python scripts/run_dense.py --model minilm   --variants history --rebuild         # context-length study
uv run python scripts/run_dense.py --model minilm   --variants history --recent-first
uv run python scripts/run_dense.py --model minilm   --variants history --query-max-len 512
uv run python scripts/run_dense.py --model bge-base --variants history --rebuild
uv run python scripts/run_dense.py --model bge-base --variants history --recent-first

uv run python scripts/dense_grid.py --model minilm      # ~5 min: query settings search
uv run python scripts/dense_grid.py --model bge-base    # ~15 min

uv run python scripts/run_fusion.py --systems bm25-qonly bge-base-qonly --name hybrid-qonly       # weights tuned on train
uv run python scripts/run_fusion.py --systems bm25-history bge-base-history --name hybrid-history
uv run python scripts/run_rerank.py --model m3 --first-stage hybrid-qonly --mode q-last2 --budget 128 --depth 50 \
    --fuse-weight 0.7 --name rerank-qonly                                    # GPU: ~15 min on a T4
uv run python scripts/run_rerank.py --model m3 --first-stage hybrid-history --mode q-last2 --budget 128 --depth 50 \
    --fuse-weight 0.5 --name rerank-history                                  # see results/rerank/experiments.md
uv run python scripts/latency.py --depths 20 50                              # re-ranking time per turn

uv run python scripts/mine_negatives.py                                      # fine-tuning, GPU: ~12 min on a T4
uv run --with datasets --with accelerate python scripts/train_reranker.py
uv run python scripts/run_rerank.py --model <model> --first-stage hybrid-qonly --mode q-all --budget 256 --depth 50 \
    --fuse-weight 0.7 --name rerank-ft-fused-qonly
uv run python scripts/finetune_report.py                                     # see results/finetune/report.md

uv run python scripts/run_rerank.py --model reteco-team/reranker-m3-ft --first-stage hybrid-qonly --mode q-all \
    --budget 1000000 --depth 100 --max-length 1024 --name rerank-m3ft-qonly  # fine-tuned m3, ~2 min on an H100
uv run python scripts/run_fusion.py --systems hybrid-qonly rerank-m3ft-qonly --weights 0.3 0.7 --k 60 --split dev \
    --name rerank-m3ft-fused-qonly
uv run --with vllm==0.35.0 --with ftfy python scripts/run_llm_rerank.py --first-stage rerank-m3ft-qonly \
    --name rerank-rr-qonly                                                   # ReasonRank-7B, ~3 min on an H100
uv run python scripts/run_fusion.py --systems rerank-m3ft-qonly rerank-rr-qonly --weights 0.5 0.5 --k 60 --split dev \
    --name rerank-rr-mix-qonly

uv run python scripts/sample_errors.py       # picks 30 dev turns for the error analysis
uv run python scripts/make_tables.py         # all tables and figures; also updates the table in this README
uv run python scripts/check_official.py      # optional, ~10 min: checks every run with the official tools
```

</details>

Most scripts have a short note at the top saying what they do and what they write. Lint with `uv run ruff check`.

## Project structure

<details>
<summary>Show directory tree</summary>

```text
SemEval-RETECO/
├── src/semeval_reteco/      the library, one file per job
│   ├── config.py            paths, the 11 domains, the splits
│   ├── data.py              reads documents, conversation turns and relevance labels
│   ├── queries.py           builds the query text for a turn (current / q-only / history)
│   ├── bm25.py              BM25 search, same settings as the official baseline
│   ├── embeddings.py        dense models: encode documents and queries, FAISS search
│   ├── evaluate.py          metrics per turn, averages, run files, metrics files
│   ├── stats.py             bootstrap test: "is A really better than B?"
│   ├── fusion.py            weighted reciprocal rank fusion of several runs
│   ├── rerank_query.py      the query text a re-ranker reads (question + recent history)
│   ├── rerank.py            cross-encoder re-ranking of first-stage candidates
│   ├── llm_rerank.py        listwise re-ranking with a reasoning LLM (ReasonRank-7B): prompt and answer parsing
│   └── finetune.py          training data for the re-ranker: hard negatives, groups, held-out conversations
├── scripts/                 the steps you run (see "Getting started")
├── notebooks/               the Kaggle notebooks the re-ranker experiments and fine-tuning ran in
├── tests/                   118 tests (pytest)
├── results/                 everything here is made by the scripts
│   ├── tables/              main results, by depth, by domain, comparisons, context length, error types
│   ├── figures/             plots used in this README and the slides
│   ├── metrics/             the score of every turn for every system (all tables are built from these)
│   ├── bm25/                BM25 baseline and BM25 settings search
│   ├── dense_grid/          dense query settings search
│   ├── rerank/              re-ranker experiments, train subset, latency, prototype report (stage 3)
│   ├── finetune/            re-ranker fine-tuning: report, training log, dev results
│   ├── error_analysis/      the 30 sampled turns and their error labels; zero_turns/ sheets for two annotators
│   └── eda/                 data statistics
├── data/                    downloaded data and vectors (not in git)
├── pyproject.toml, uv.lock  packages and their exact versions
└── README.md
```

</details>

Run files (the ranked lists, `results/runs/`) are not in git; the scripts recreate them.

## AI usage

We used [Claude Code](https://www.anthropic.com/claude-code) (Anthropic) as a coding assistant: to write and refactor
code, to format code and documents, and to draft parts of this README. The team decided what to run and reviewed
the changes. Every number in this repository comes from the scripts here, is checked by the tests and the bootstrap,
and can be reproduced with the commands in [Getting started](#getting-started).

## Data and license

Data: RECOR (Ali et al., Findings of ACL 2026), CC-BY-SA-4.0, via the official RETECO release. Code: MIT license.
