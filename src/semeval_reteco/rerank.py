"""Cross-encoder re-ranking of first-stage candidates.

The query text comes from rerank_query.build_rerank_query, the same text fine-tuning trains on.
Only the top `depth` candidates of a turn are re-scored; the rest stay below them in first-stage order.
Equal re-ranker scores keep the first-stage order. `fuse` combines the re-ranked run with the first stage by
weighted reciprocal rank fusion (fusion.rrf).
"""
import random
from collections import defaultdict
from functools import cache

from semeval_reteco.evaluate import bucket
from semeval_reteco.fusion import rrf
from semeval_reteco.rerank_query import DEFAULT_BUDGET, DEFAULT_MODE, MAX_LENGTH, build_rerank_query

RERANKERS = {
    "bgebase": "BAAI/bge-reranker-base",
    "minilm": "cross-encoder/ms-marco-MiniLM-L-6-v2",
    "m3": "BAAI/bge-reranker-v2-m3",
}
BATCH_SIZE = {"bgebase": 64, "minilm": 256, "m3": 32}  # Kaggle T4, fp16; halve on out-of-memory
DEFAULT_MODEL = "bgebase"
DEFAULT_DEPTH = 50


def resolve(name):
    """A RERANKERS key or any Hugging Face path -> Hugging Face path."""
    return RERANKERS.get(name, name)


def short_name(name):
    """A RERANKERS key, or the last part of a Hugging Face path, for system names."""
    path = resolve(name)
    for key, hf in RERANKERS.items():
        if hf == path:
            return key
    return path.rstrip("/").rsplit("/", 1)[-1].lower()


@cache
def load_reranker(name=DEFAULT_MODEL, max_length=MAX_LENGTH):
    import torch
    from sentence_transformers import CrossEncoder

    device = "cuda" if torch.cuda.is_available() else "cpu"
    return CrossEncoder(resolve(name), max_length=max_length, device=device)


def predict(model, pairs, batch_size):
    """Scores (query, doc) pairs. Pairs are sent longest first, so batches need little padding; the scores come
    back in the input order. On a GPU the model runs in fp16. Scores are raw logits: a sigmoid squeezes a confident
    (fine-tuned) model's best documents to 1.0 in fp16 and turns their order into ties."""
    if not pairs:
        return []
    order = sorted(range(len(pairs)), key=lambda i: -(len(pairs[i][0]) + len(pairs[i][1])))
    batch = [pairs[i] for i in order]
    import torch
    kwargs = dict(batch_size=batch_size, show_progress_bar=False, activation_fn=torch.nn.Identity())
    if getattr(getattr(model, "device", None), "type", None) == "cuda":
        with torch.autocast("cuda", dtype=torch.float16):
            scores = model.predict(batch, **kwargs)
    else:
        scores = model.predict(batch, **kwargs)
    out = [0.0] * len(pairs)
    for i, s in zip(order, scores):
        out[i] = float(s)
    return out


def first_stage_order(docs):
    """Doc ids of one turn by descending first-stage score; ties keep the given order."""
    return sorted(docs, key=lambda d: -docs[d])


def rerank(model, query, docs, batch_size=64):
    """docs: (doc_id, text) pairs in first-stage order. Returns (doc_id, score) by descending score, ties in the
    given order."""
    scores = predict(model, [(query, text) for _, text in docs], batch_size)
    return sorted(zip((d for d, _ in docs), scores), key=lambda x: -x[1])


def rerank_run(run, turns, texts, model, mode=DEFAULT_MODE, budget=DEFAULT_BUDGET, depth=DEFAULT_DEPTH,
        batch_size=64):
    """Re-ranks the top `depth` candidates of every turn in `turns` (turns missing from `run` are skipped).

    texts: doc_id -> document text. Returns a run with strictly decreasing scores: the re-ranked top `depth`, then
    the other candidates in first-stage order. Pairs of all turns are scored together, so batches stay full."""
    jobs = []
    pairs = []
    for t in turns:
        if t["qid"] not in run:
            continue
        ranked = first_stage_order(run[t["qid"]])
        query = build_rerank_query(t, mode, budget)
        top = ranked[:depth]
        jobs.append((t["qid"], ranked, len(pairs), len(top)))
        pairs += [(query, texts[d]) for d in top]

    scores = predict(model, pairs, batch_size)
    out = {}
    for qid, ranked, start, n in jobs:
        top = sorted(zip(ranked[:n], scores[start:start + n]), key=lambda x: -x[1])
        order = [d for d, _ in top] + ranked[n:]
        out[qid] = {d: float(len(order) - i) for i, d in enumerate(order)}
    return out

def fuse(first, reranked, weight, k=60):
    """Fuses the first stage with the re-ranked run by weighted RRF (fusion.rrf): the first stage gets weight
    1 - weight, the re-ranked run gets weight. 0 gives the first stage, 1 the re-ranked run; ties keep the
    first-stage order. Returns a run with strictly decreasing scores for the turns in `reranked`."""
    first = {qid: first.get(qid, {}) for qid in reranked}
    return rrf([first, reranked], [1 - weight, weight], k=k)

def sample_subset(turns, per_bucket=60, seed=0):
    """(domain, qid) pairs: `per_bucket` turns from each depth T1..T5+, drawn from all domains together."""
    by_bucket = defaultdict(list)
    for t in turns:
        by_bucket[bucket(t["qid"])].append((t["domain"], t["qid"]))
    rng = random.Random(seed)
    picked = []
    for b in sorted(by_bucket):
        pool = sorted(by_bucket[b])
        picked += rng.sample(pool, min(per_bucket, len(pool)))
    return sorted(picked)
