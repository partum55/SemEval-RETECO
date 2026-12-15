"""Re-ranks first-stage candidates with a cross-encoder, on all 11 domains of one split.

Run: uv run python scripts/run_rerank.py --first-stage bge-base-qonly --model bgebase --mode q-all --budget 256 \
        --depth 50 --split dev [--fuse-weight 0.6] [--qids-file results/rerank/train_subset.txt] [--name rerank-qonly]
Make the train subset once: uv run python scripts/run_rerank.py --write-subset results/rerank/train_subset.txt

Reads results/runs/<domain>/<split>_<first-stage>.run (made by bm25_baseline.py / run_dense.py / run_fusion.py).
Writes results/runs/<domain>/<split>_<name>.run and scores per turn to results/metrics/<name>.csv.
With --fuse-weight w the re-ranked run is fused with the first stage (weighted RRF, k=60, via fusion.rrf) and
the fused run is what gets written.
Without --name the system is called x-rerank-<model>-<first-stage>-<mode>-b<budget>-d<depth>[-rrf<w>]-<split>
[-<qids file>].
"""

import argparse
import time
from pathlib import Path

from semeval_reteco.config import DOMAINS, ROOT, SPLITS
from semeval_reteco.data import load_corpus, load_qrels, load_turns
from semeval_reteco.evaluate import BUCKETS, METRICS, macro, read_run, save_metrics, summarize, topic_scores, write_run
from semeval_reteco.rerank import (
    BATCH_SIZE,
    DEFAULT_DEPTH,
    DEFAULT_MODEL,
    fuse,
    load_reranker,
    rerank_run,
    sample_subset,
    short_name,
)
from semeval_reteco.rerank_query import DEFAULT_BUDGET, DEFAULT_MODE, MAX_LENGTH, MODES

RUNS_DIR = ROOT / "results" / "runs"


def read_qids(path):
    """Lines "domain<TAB>qid" (turn ids are unique only inside a domain)."""
    with open(path, encoding="utf-8") as f:
        return {tuple(line.split()) for line in f if line.strip()}


def write_subset(path, per_bucket=60, seed=0):
    turns = [t for d in DOMAINS for t in load_turns(d, "train")]
    picked = sample_subset(turns, per_bucket, seed)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("".join(f"{d}\t{q}\n" for d, q in picked), encoding="utf-8")
    print(f"{len(picked)} train turns -> {path}")


def report(label, per_topic):
    results = {d: summarize(scores) for (d, _), scores in per_topic.items() if scores}
    m = macro(results)
    # by depth: average over the domains that have turns of that depth (a subset can miss some)
    by_depth = " ".join(f"{sum(v) / len(v):.3f}" if (v := [r[b]['nDCG@10'] for r in results.values() if b in r])
        else "  -  " for b in BUCKETS[1:])
    print(f"{label:<12} " + "  ".join(f"{m[n]:>9.4f}" for n in METRICS.values()) + f"  {by_depth}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--first-stage", help="candidate system, e.g. bge-base-qonly, bm25-history, hybrid-qonly")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="bgebase / minilm / m3 or any Hugging Face path")
    parser.add_argument("--mode", default=DEFAULT_MODE, choices=MODES)
    parser.add_argument("--budget", type=int, default=DEFAULT_BUDGET, help="query tokens, history included")
    parser.add_argument("--depth", type=int, default=DEFAULT_DEPTH, help="candidates re-ranked per turn")
    parser.add_argument("--split", default="dev", choices=SPLITS)
    parser.add_argument("--qids-file", help="only these turns (lines: domain<TAB>qid)")
    parser.add_argument("--name", help="system name for the run files and metrics/<name>.csv")
    parser.add_argument("--fuse-weight", type=float,
    help="fuse with the first stage: weight of the re-ranker in weighted RRF (0..1)")
    parser.add_argument("--max-length", type=int, default=MAX_LENGTH, help="tokens per (query, document) pair")
    parser.add_argument("--batch-size", type=int, help="default: by model (rerank.BATCH_SIZE), 64 for other models")
    parser.add_argument("--write-subset", metavar="PATH", help="write the train subset (60 turns per depth, seed 0)")
    args = parser.parse_args()

    if args.write_subset:
        write_subset(args.write_subset)
        return
    if not args.first_stage:
        parser.error("--first-stage is required")
    if args.fuse_weight is not None and not 0 <= args.fuse_weight <= 1:
        parser.error("--fuse-weight must be between 0 and 1")

    model_key = short_name(args.model)
    fused = f"-rrf{args.fuse_weight:g}" if args.fuse_weight is not None else ""
    name = args.name or (f"x-rerank-{model_key}-{args.first_stage}-{args.mode}-b{args.budget}-d{args.depth}{fused}"
        f"-{args.split}" + (f"-{Path(args.qids_file).stem}" if args.qids_file else ""))
    batch_size = args.batch_size or BATCH_SIZE.get(model_key, 64)
    wanted = read_qids(args.qids_file) if args.qids_file else None

    model = load_reranker(args.model, args.max_length)

    start = time.time()
    reranked, first, final = {}, {}, {}
    n_turns = 0
    for domain in DOMAINS:
        turns = load_turns(domain, args.split)
        qrels = load_qrels(domain, args.split)
        if wanted is not None:
            turns = [t for t in turns if (domain, t["qid"]) in wanted]
            qrels = {q: r for q, r in qrels.items() if (domain, q) in wanted}
        if not turns:
            continue
        run = read_run(RUNS_DIR / domain / f"{args.split}_{args.first_stage}.run")
        run = {t["qid"]: run.get(t["qid"], {}) for t in turns}
        needed = {d for docs in run.values() for d in docs}
        ids, texts = load_corpus(domain)
        texts = {d: x for d, x in zip(ids, texts) if d in needed}

        out = rerank_run(run, turns, texts, model, args.mode, args.budget, args.depth, batch_size)
        result = fuse(run, out, args.fuse_weight) if args.fuse_weight is not None else out
        write_run(RUNS_DIR / domain / f"{args.split}_{name}.run", result, name)
        first[domain, args.split] = topic_scores(run, qrels)
        reranked[domain, args.split] = topic_scores(out, qrels)
        final[domain, args.split] = topic_scores(result, qrels)
        n_turns += len(turns)
        print(f"{domain}: {len(turns)} turns, {time.time() - start:.0f}s", flush=True)
    save_metrics(name, final)

    print(f"\n{name}: {n_turns} {args.split} turns, {time.time() - start:.0f}s, batch {batch_size}")
    print("system       " + "  ".join(f"{m:>9}" for m in METRICS.values()) + "  nDCG@10 " + " ".join(BUCKETS[1:]))
    report("first stage", first)
    report("re-ranked", reranked)
    if args.fuse_weight is not None:
        report(f"fused w={args.fuse_weight:g}", final)


if __name__ == "__main__":
    main()
