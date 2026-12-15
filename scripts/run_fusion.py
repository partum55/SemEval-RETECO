"""Weighted RRF of first-stage runs (the hybrid), on all 11 domains.

Run: uv run python scripts/run_fusion.py --systems bm25-qonly bge-base-qonly --name hybrid-qonly
     uv run python scripts/run_fusion.py --systems bm25-history bge-base-history --name hybrid-history

Reads results/runs/<domain>/<split>_<system>.run, writes results/runs/<domain>/<split>_<name>.run for train and dev
and scores per turn to results/metrics/<name>.csv. Without --weights / --k both are chosen on TRAIN only: the grid
below is searched by train macro nDCG@10 and the best setting is used for both splits. Dev is only reported.
"""
import argparse

from semeval_reteco.config import DOMAINS, ROOT, SPLITS
from semeval_reteco.data import load_qrels
from semeval_reteco.evaluate import macro, read_run, save_metrics, summarize, topic_scores, write_run
from semeval_reteco.fusion import rrf
from semeval_reteco.stats import paired_bootstrap

RUNS_DIR = ROOT / "results" / "runs"
DEPTH = 100
K_GRID = (10, 20, 40, 60, 80, 100)
W_GRID = [round(i / 10, 1) for i in range(11)]  # weight of the first system; two systems only


def load(systems, split):
    return {d: [read_run(RUNS_DIR / d / f"{split}_{s}.run") for s in systems] for d in DOMAINS}


def score(runs, qrels, weights, k):
    return {(d, split): topic_scores(rrf(r, weights, k, DEPTH), qrels[d, split]) for (d, split), r in runs.items()}


def ndcg(per_topic):
    return macro({key: summarize(s) for key, s in per_topic.items()})["nDCG@10"]


def tune(runs, qrels, n_systems):
    """-> (weights, k) with the best train macro nDCG@10; ties go to k=60 and the weights closest to equal."""
    grid = [([w, round(1 - w, 1)], k) for k in K_GRID for w in W_GRID] if n_systems == 2 else \
        [([1.0] * n_systems, k) for k in K_GRID]
    found = [(ndcg(score(runs, qrels, w, k)), w, k) for w, k in grid]
    best = max(s for s, _, _ in found)
    print("train macro nDCG@10, best 5:", *(f"  w={w} k={k}: {s:.4f}" for s, w, k in sorted(found, reverse=True)[:5]),
        sep="\n")
    ties = [(w, k) for s, w, k in found if s > best - 1e-12]
    return min(ties, key=lambda x: (abs(x[1] - 60), abs(x[0][0] - x[0][-1])))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--systems", nargs="+", required=True, help="runs to fuse, e.g. bm25-qonly bge-base-qonly")
    parser.add_argument("--name", required=True, help="system name for the run files and metrics/<name>.csv")
    parser.add_argument("--weights", nargs="+", type=float, help="one per system; default: chosen on train")
    parser.add_argument("--k", type=int, help="default: chosen on train")
    parser.add_argument("--split", nargs="+", default=list(SPLITS), choices=SPLITS)
    args = parser.parse_args()
    if args.weights and len(args.weights) != len(args.systems):
        parser.error("give one weight per system")

    runs = {(d, s): r for s in args.split for d, r in load(args.systems, s).items()}
    qrels = {(d, s): load_qrels(d, s) for d, s in runs}
    weights, k = args.weights, args.k
    if weights is None or k is None:
        if "train" not in args.split:
            parser.error("without --weights and --k, train is needed to choose them")
        train = {key: r for key, r in runs.items() if key[1] == "train"}
        tuned_w, tuned_k = tune(train, qrels, len(args.systems))
        weights, k = weights or tuned_w, k or tuned_k
    print(f"\n{args.name}: weights {weights}, k {k}, depth {DEPTH}")

    fused, per_topic = {}, {}
    for (d, s), r in runs.items():
        fused[d, s] = rrf(r, weights, k, DEPTH)
        write_run(RUNS_DIR / d / f"{s}_{args.name}.run", fused[d, s], args.name)
        per_topic[d, s] = topic_scores(fused[d, s], qrels[d, s])
    save_metrics(args.name, per_topic)

    for s in args.split:
        print(f"{s}: {args.name} {ndcg({key: v for key, v in per_topic.items() if key[1] == s}):.4f}", end="")
        for i, system in enumerate(args.systems):
            alone = {(d, s): topic_scores(runs[d, s][i], qrels[d, s]) for d in DOMAINS}
            mine = {key: v for key, v in per_topic.items() if key[1] == s}
            diff, low, high = paired_bootstrap(mine, alone, splits=(s,))
            print(f" | vs {system} {ndcg(alone):.4f}: {diff:+.4f} [{low:+.4f}, {high:+.4f}]", end="")
        print()


if __name__ == "__main__":
    main()
