"""Per-turn re-ranking latency of the final re-ranker on this machine, one turn at a time (as at query time).

Run: uv run python scripts/latency.py [--model m3] [--depths 20 50] [--turns 30]

Candidates: bge-base-qonly runs (results/runs/). Query: rerank_query mode q-last2, budget 128, as in the final
system. Turns are drawn from all dev turns with seed 0; the first turn is a warm-up and not timed.
Writes results/rerank/latency.md: one section per device, so runs on a GPU and on a CPU sit side by side.
"""
import argparse
import platform
import random
import statistics
import time

import torch

from semeval_reteco.config import DOMAINS, ROOT
from semeval_reteco.data import load_corpus, load_turns
from semeval_reteco.evaluate import read_run
from semeval_reteco.rerank import BATCH_SIZE, load_reranker, rerank_run, resolve, short_name

RUNS_DIR = ROOT / "results" / "runs"
OUT = ROOT / "results" / "rerank" / "latency.md"
FIRST_STAGE, MODE, BUDGET = "bge-base-qonly", "q-last2", 128


def cpu_name():
    try:
        for line in open("/proc/cpuinfo", encoding="utf-8"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="m3")
    parser.add_argument("--depths", nargs="+", type=int, default=[20, 50])
    parser.add_argument("--turns", type=int, default=30)
    args = parser.parse_args()

    turns = [t for d in DOMAINS for t in load_turns(d, "dev")]
    picked = random.Random(0).sample(turns, args.turns + 1)
    runs, texts = {}, {}
    for d in {t["domain"] for t in picked}:
        runs[d] = read_run(RUNS_DIR / d / f"dev_{FIRST_STAGE}.run")
        ids, docs = load_corpus(d)
        texts[d] = dict(zip(ids, docs))
    model = load_reranker(args.model)
    batch = BATCH_SIZE.get(short_name(args.model), 64)
    device = "GPU " + torch.cuda.get_device_name() if torch.cuda.is_available() else \
        f"CPU {cpu_name()}, {torch.get_num_threads()} threads"

    rows = []
    for depth in args.depths:
        times = []
        for i, t in enumerate(picked):
            run = {t["qid"]: runs[t["domain"]][t["qid"]]}
            start = time.perf_counter()
            rerank_run(run, [t], texts[t["domain"]], model, MODE, BUDGET, depth, batch)
            if i:  # turn 0 is the warm-up
                times.append(time.perf_counter() - start)
        times.sort()
        rows.append((depth, statistics.median(times), statistics.mean(times), times[int(0.9 * (len(times) - 1))],
            depth * len(times) / sum(times)))
        print(f"depth {depth}: median {rows[-1][1]:.2f}s per turn", flush=True)

    section = [f"## {resolve(args.model)}, {device}", "",
        f"torch {torch.__version__}; fp16 on GPU, fp32 on CPU; batch {batch}. One turn at a time, {args.turns} dev "
        f"turns (seed 0) after one warm-up turn; candidates {FIRST_STAGE}, "
        f"query mode {MODE}, budget {BUDGET}. Time covers query building and scoring, not model loading or the first "
        "stage.", "",
        "| depth | median s/turn | mean s/turn | p90 s/turn | pairs/s |", "|---|---|---|---|---|",
        *(f"| {d} | {med:.2f} | {mean:.2f} | {p90:.2f} | {pps:.1f} |" for d, med, mean, p90, pps in rows), ""]
    # keep the sections of other devices
    old = OUT.read_text(encoding="utf-8").split("\n## ")[1:] if OUT.exists() else []
    keep = ["## " + s.rstrip() + "\n" for s in old if not s.startswith(section[0][3:])]
    OUT.write_text("\n".join(["# Re-ranking latency\n", *keep, *section]), encoding="utf-8")
    print(OUT.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
