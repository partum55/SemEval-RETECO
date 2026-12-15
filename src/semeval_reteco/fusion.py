"""Weighted reciprocal rank fusion of several runs. Standard library only, so it can be imported from anywhere."""

ROUND = 12  # digits kept before comparing fused scores: float noise must not decide a tie


def ranked(docs, depth):
    """{doc: score} -> docs by score, highest first; equal scores keep the dict order. Only the top `depth`."""
    return sorted(docs, key=lambda d: -docs[d])[:depth]


def rrf(runs, weights=None, k=60, depth=100):
    """score(d) = sum_i weights[i] / (k + rank_i(d)), with rank_i from 1 over the top `depth` of run i.

    runs: [{qid: {doc: score}}]; the output has the qids of the first run and every doc that entered the fusion,
    in fused order with strictly decreasing scores n, n-1, ..., 1. Equal fused scores keep the order of the first
    run, then of the second run for the docs the first one lacks, and so on.
    """
    weights = [1.0] * len(runs) if weights is None else list(weights)
    if len(weights) != len(runs):
        raise ValueError(f"{len(runs)} runs but {len(weights)} weights")
    out = {}
    for qid in runs[0]:
        score, order = {}, {}
        for run, w in zip(runs, weights):
            for rank, doc in enumerate(ranked(run.get(qid, {}), depth), 1):
                score[doc] = score.get(doc, 0.0) + w / (k + rank)
                order.setdefault(doc, len(order))
        docs = sorted(score, key=lambda d: (-round(score[d], ROUND), order[d]))
        out[qid] = {d: float(len(docs) - i) for i, d in enumerate(docs)}
    return out
