# Cross-encoder re-ranking: experiments

Scripts were run on a Kaggle GPU (Tesla T4, fp16). Train was used for decisions.

## Summary

- `rerank-qonly` (bge-reranker-v2-m3 over the hybrid BM25 + bge-base candidates, the last two questions as history,
  fused with the candidates by weighted RRF) reaches **0.4000** nDCG@10 on dev against **0.3222** for unadapted
  bge-base: **+0.078, 95% CI [+0.055, +0.102]**. The proposal's goal, beating unadapted bge-base on dev with a
  bootstrap CI, is met. Over its own candidates (hybrid-qonly, 0.3525) the re-ranker adds **+0.048 [+0.029, +0.067]**.
- With the dataset's gold answers in the history, re-ranking adds nothing: `rerank-history` 0.4557 against 0.4551
  for its candidates (hybrid-history), +0.001 [−0.015, +0.015]; against BM25 with full history +0.018 [−0.008, +0.044].
- The model matters most. bge-reranker-base and MiniLM make the ranking **worse** than the first stage as soon as the
  query carries conversation history; bge-reranker-v2-m3 is the only one that beats the first stage.
- Short history works best: the last two questions (budget 128 tokens) beat the current question alone and all
  earlier questions. Long gold answers in the query hurt every re-ranker we tried.
- Fusing the re-ranked list with its candidates (weighted RRF, k=60) helps on top of the re-ranker alone; better
  candidates (the hybrid) help further.

## Setup

| | |
|---|---|
| Query text | `rerank_query.build_rerank_query` (shared with fine-tuning): question + `Conversation History:` + earlier turns, oldest first; the budget drops whole turns, oldest first |
| Pair length | 512 tokens (`MAX_LENGTH`); the document is truncated |
| Depth | top 50 candidates re-scored, the rest kept below in first-stage order |
| Fusion | `--fuse-weight w`: `fusion.rrf([candidates, re-ranked], weights=[1 − w, w], k=60)` (`rerank.fuse`) |
| Train subset | 300 train turns, 60 per depth T1..T5+, seed 0, all domains pooled (`train_subset.txt`) |
| Selection rule | best macro nDCG@10 on the subset; a difference < 0.005 is a tie, then the cheaper setting wins |
| Statistics | paired bootstrap over conversations within domain, 10,000 resamples (`stats.paired_bootstrap`) |

Fusion weights were chosen with fuse_eval.py from the notebook (same formula as fusion.rrf); the final systems use fusion.rrf via --fuse-weight, which gives the same numbers.

## Ceiling: recall of the candidates

A re-ranker can only reorder what the first stage found.

| candidates | split | R@10 | R@20 | R@50 | R@100 |
|---|---|---|---|---|---|
| bge-base-qonly | dev | 0.477 | 0.597 | 0.726 | 0.808 |
| bm25-qonly | dev | 0.420 | 0.510 | 0.645 | 0.730 |
| hybrid-qonly | dev | 0.517 | | | 0.850 |
| bge-base-history | dev | 0.540 | 0.654 | 0.778 | 0.854 |
| bm25-history | dev | 0.564 | 0.654 | 0.756 | 0.824 |
| hybrid-history | dev | 0.636 | | | 0.903 |
| bge-base-qonly | train | 0.499 | 0.608 | 0.735 | 0.815 |
| bm25-qonly | train | 0.425 | 0.532 | 0.662 | 0.740 |
| bge-base-history | train | 0.585 | 0.693 | 0.799 | 0.862 |
| bm25-history | train | 0.592 | 0.678 | 0.775 | 0.829 |

R@20 and R@50 of the hybrid were not computed.

## Step 1–2: model and history (train subset)

First stage on the subset: bge-base-qonly **0.4095**, bm25-history **0.5064**. Re-ranker alone, no fusion.

### Without gold answers (candidates bge-base-qonly)

| model | mode | budget | nDCG@10 | T1 | T2 | T3 | T4 | T5+ |
|---|---|---|---|---|---|---|---|---|
| first stage | | | **0.4095** | 0.397 | 0.398 | 0.405 | 0.431 | 0.424 |
| MiniLM | q-all | 256 | 0.3399 | 0.435 | 0.324 | 0.294 | 0.296 | 0.350 |
| bge-reranker-base | current | – | 0.2653 | 0.357 | 0.279 | 0.221 | 0.223 | 0.225 |
| bge-reranker-base | q-last2 | 128, 256 | 0.3228 | 0.357 | 0.310 | 0.338 | 0.324 | 0.260 |
| bge-reranker-base | q-all | 128 | 0.3322 | 0.357 | 0.310 | 0.338 | 0.344 | 0.281 |
| bge-reranker-base | q-all | 256 | 0.3266 | 0.357 | 0.310 | 0.338 | 0.332 | 0.277 |
| m3 | current | – | 0.3419 | 0.457 | 0.338 | 0.270 | 0.333 | 0.359 |
| m3 | q-last2 | 128 | 0.4245 | 0.457 | 0.393 | 0.441 | 0.416 | 0.435 |
| m3 | q-all | 128 | 0.4270 | 0.457 | 0.393 | 0.441 | 0.417 | 0.421 |
| m3 | q-all | 256 | 0.4215 | 0.457 | 0.393 | 0.441 | 0.415 | 0.410 |

### With gold answers (candidates bm25-history)

| model | mode | budget | nDCG@10 | T1 | T2 | T3 | T4 | T5+ |
|---|---|---|---|---|---|---|---|---|
| first stage | | | **0.5064** | 0.379 | 0.543 | 0.544 | 0.572 | 0.510 |
| bge-reranker-base | qa-last2 = qa-all | 128 | 0.3253 | 0.423 | 0.313 | 0.281 | 0.293 | 0.335 |
| bge-reranker-base | qa-last2 = qa-all | 256 | 0.2848 | 0.423 | 0.251 | 0.243 | 0.273 | 0.286 |
| m3 | qa-all | 128 | 0.3938 | 0.489 | 0.396 | 0.304 | 0.395 | 0.455 |
| m3 | qa-all | 256 | 0.3948 | 0.489 | 0.410 | 0.335 | 0.425 | 0.350 |

`qa-last2` and `qa-all` give the same text: gold answers are long, so at most the last one or two turns fit the
budget either way.

Observations:
- On T1 (no history) every re-ranker beats BM25, and m3 beats bge-base; from T2 on, bge-reranker-base and MiniLM
  fall well below the first stage. Unadapted cross-encoders trained on short web queries do not read a
  conversational query well.
- History helps m3 (current 0.342 → q-last2 0.425), but more than two earlier questions adds nothing.
- On dev, bge-reranker-base (q-all, 256, depth 50) gave 0.2831 against 0.3222 (a code check before the grid).

## Step 3: fusion with the candidates (train subset)

Weighted RRF, k=60; w is the weight of the re-ranked list (w=0: first stage, w=1: re-ranker alone).

| re-ranker | candidates | mode / budget | alone | best fused | w |
|---|---|---|---|---|---|
| bge-reranker-base | bge-base-qonly | q-all / 128 | 0.3322 | 0.4110 | 0.2 |
| bge-reranker-base | bm25-history | qa-all / 128 | 0.3253 | 0.5064 (no gain) | 0.0 |
| m3 | bge-base-qonly | current | 0.3419 | 0.4122 | 0.5 |
| m3 | bge-base-qonly | q-last2 / 128 | 0.4245 | 0.4557 | 0.6 |
| m3 | bge-base-qonly | q-all / 128 | 0.4270 | 0.4495 | 0.6 |
| m3 | bge-base-qonly | q-all / 256 | 0.4215 | 0.4474 | 0.6 |
| m3 | bm25-history | qa-all / 128 | 0.3938 | 0.4857 | 0.5 |
| m3 | bm25-history | qa-all / 256 | 0.3948 | 0.5093 | 0.5 |

Weights tried: 0, 0.2–0.6 for bge-reranker-base; 0, 0.5–0.9, 1 for m3. The curves are flat near the best weight
(m3, q-last2 / 128: 0.4489, 0.4557, 0.4503 for w = 0.5, 0.6, 0.7).

## Step 4: candidates and depth (train subset, m3)

| candidates | mode / budget | depth | first stage | m3 alone | best fused (w) |
|---|---|---|---|---|---|
| bge-base-qonly | q-last2 / 128 | 50 | 0.4095 | 0.4245 | 0.4557 (0.6) |
| bge-base-qonly | q-last2 / 128 | 100 | 0.4095 | 0.4135 | 0.4547 (0.6) |
| bm25-qonly | q-last2 / 128 | 50 | 0.3516 | 0.4246 | 0.4366 (0.8) |
| **hybrid-qonly** | **q-last2 / 128** | **50** | 0.4287 | 0.4399 | **0.4754 (0.7)** |
| bm25-history | qa-all / 256 | 50 | 0.5064 | 0.3948 | 0.5093 (0.5) |
| bm25-history | qa-all / 256 | 100 | 0.5064 | 0.3497 | 0.4947 (0.5) |
| bm25-history | q-last2 / 128 | 50 | 0.5064 | 0.4558 | 0.5078 (0.5) |
| bge-base-history | qa-all / 256 | 50 | 0.4732 | 0.3685 | 0.4726 (0.5) |
| hybrid-history | qa-all / 256 | 50 | 0.5325 | 0.3839 | 0.5088 (0.5) |
| **hybrid-history** | **q-last2 / 128** | **50** | 0.5325 | 0.4510 | **0.5266 (0.5)** |

The hybrid runs are `run_fusion.py` with the weights chosen there on train (hybrid-qonly: bm25-qonly 0.4 +
bge-base-qonly 0.6, k=10; hybrid-history: bm25-history 0.5 + bge-base-history 0.5, k=10).

- Depth 100 ties with depth 50 (−0.001) for q-only and is worse with history, so depth 50 (half the cost).
- The hybrid is the best candidate set for q-only: +0.020 over bge-base-qonly after fusion (0.4754 vs 0.4557),
  with gains on T1, T3, T4 and T5+. Weights 0.6 and 0.7 tie (0.4742 vs 0.4754).
- With gold history no re-ranked configuration beats its own candidates: hybrid-history alone gives 0.5325, the
  best fused re-ranker 0.5266. Among the re-ranked configurations hybrid-history with q-last2 / 128 is best;
  on gold-history candidates the re-ranker does better **without** the answers in its query.
- bge-base-history has the higher recall than bm25-history but is the worse first stage to fuse with.

## Final configurations

| system | model | candidates | mode | budget | depth | fusion |
|---|---|---|---|---|---|---|
| `rerank-qonly` | bge-reranker-v2-m3 | hybrid-qonly | q-last2 | 128 | 50 | RRF, w = 0.7, k = 60 |
| `rerank-history` | bge-reranker-v2-m3 | hybrid-history | q-last2 | 128 | 50 | RRF, w = 0.5, k = 60 |

```
uv run python scripts/run_fusion.py --systems bm25-qonly bge-base-qonly --weights 0.4 0.6 --k 10 --name hybrid-qonly
uv run python scripts/run_fusion.py --systems bm25-history bge-base-history --weights 0.5 0.5 --k 10 --name hybrid-history
uv run python scripts/run_rerank.py --model m3 --first-stage hybrid-qonly --mode q-last2 --budget 128 \
    --depth 50 --fuse-weight 0.7 --split dev --name rerank-qonly
uv run python scripts/run_rerank.py --model m3 --first-stage hybrid-history --mode q-last2 --budget 128 \
    --depth 50 --fuse-weight 0.5 --split dev --name rerank-history
```

**Order of work.** The hybrid runs became available only after a first version of the final systems (bge-base-qonly
and bm25-history candidates, steps 1–4 without the hybrid) had been run on dev. The hybrid was then tested as
candidates on the train subset with the same selection rule, it won, and the final systems were re-run on dev.
Both dev results are reported below; no setting was chosen by its dev score.

## Dev results

| system | nDCG@10 | MAP@10 | Recall@10 | Recall@100 | MRR | T1 | T2 | T3 | T4 | T5+ |
|---|---|---|---|---|---|---|---|---|---|---|
| bge-base-qonly (baseline) | 0.3222 | 0.2410 | 0.4765 | 0.8076 | 0.3271 | 0.308 | 0.305 | 0.334 | 0.365 | 0.341 |
| hybrid-qonly (candidates) | 0.3525 | 0.2689 | 0.5171 | 0.8503 | 0.3512 | 0.331 | 0.345 | 0.363 | 0.394 | 0.357 |
| m3 alone over hybrid-qonly | 0.3914 | 0.3017 | 0.5562 | 0.8503 | 0.4043 | 0.403 | 0.398 | 0.399 | 0.387 | 0.292 |
| **rerank-qonly** | **0.4000** | 0.3109 | 0.5605 | 0.8503 | 0.4147 | 0.399 | 0.401 | 0.414 | 0.421 | 0.306 |
| bm25-history (baseline) | 0.4377 | 0.3610 | 0.5639 | 0.8240 | 0.4613 | 0.262 | 0.498 | 0.509 | 0.498 | 0.436 |
| hybrid-history (candidates) | 0.4551 | 0.3593 | 0.6362 | 0.9032 | 0.4583 | 0.330 | 0.485 | 0.513 | 0.532 | 0.444 |
| m3 alone over hybrid-history | 0.4058 | 0.3129 | 0.5786 | 0.9032 | 0.4150 | 0.404 | 0.416 | 0.415 | 0.408 | 0.315 |
| **rerank-history** | **0.4557** | 0.3588 | 0.6350 | 0.9032 | 0.4632 | 0.370 | 0.469 | 0.493 | 0.530 | 0.394 |

Paired bootstrap on dev. The comparisons with bge-base-qonly and bm25-history were declared in the plan; the ones
with the hybrid show what the re-ranker adds over its own candidates.

| A | B | Δ nDCG@10 (A − B) | 95% CI | verdict |
|---|---|---|---|---|
| rerank-qonly | bge-base-qonly | +0.0778 | [+0.0545, +0.1020] | A better |
| rerank-qonly | hybrid-qonly | +0.0475 | [+0.0286, +0.0668] | A better |
| rerank-history | bm25-history | +0.0180 | [−0.0082, +0.0436] | no clear difference |
| rerank-history | hybrid-history | +0.0006 | [−0.0152, +0.0153] | no clear difference |

First version, before the hybrid (same model and modes; candidates bge-base-qonly with w = 0.6 and bm25-history
with qa-all / 256, w = 0.5):

| system | nDCG@10 | vs baseline | 95% CI |
|---|---|---|---|
| rerank-qonly v1 | 0.3834 | +0.0612 vs bge-base-qonly | [+0.0427, +0.0802] |
| rerank-history v1 | 0.4335 | −0.0042 vs bm25-history | [−0.0260, +0.0170] |

T5+ is the weakest depth for every re-ranked system on dev (rerank-qonly 0.306 against 0.357 for its candidates),
but dev has only 104 such turns.

## Limitations

- Selection used 300 train turns; differences of about 0.01 between configurations are within noise there.
- The fusion weight was chosen on the same subset as the rest of the configuration.
- The hybrid was tested after the first version had been seen on dev (see "Order of work").
- m3 was not tried with depth 20, and the hybrid's own weights (k=10 is the edge of its grid) were taken as given.
- rerank-history depends on the gold answers of earlier turns, which the test set may not provide.

## Conclusion

An unadapted cross-encoder is not enough on its own: bge-reranker-base and MiniLM degrade a strong bi-encoder as
soon as the query contains conversation history. A larger re-ranker, bge-reranker-v2-m3, given only the last two
questions as context over hybrid BM25 + bge-base candidates and fused with them, improves nDCG@10 on dev from
0.322 to 0.400 (+0.078, 95% CI [+0.055, +0.102]) in the realistic setting without gold answers, and adds +0.048
over its own candidates. When the history includes the gold answers, the first stage already uses them well and
re-ranking brings no gain. Whether fine-tuning lets the smaller bge-reranker-base read conversational queries is
tested separately (`results/finetune/report.md`).
