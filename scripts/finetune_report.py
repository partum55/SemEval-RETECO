"""Dev results of the fine-tuned re-ranker: macro nDCG@10, by depth, and paired bootstrap CIs.

Run: uv run python scripts/finetune_report.py   (after the run_rerank.py evaluations of the fine-tuned model)

Reads results/metrics/<system>.csv, skips comparisons whose systems are missing, and writes
results/finetune/dev_results.json. Each comparison was fixed before the dev numbers were seen.
"""
import json

from semeval_reteco.config import ROOT
from semeval_reteco.evaluate import BUCKETS, METRICS_DIR, load_metrics, macro, summarize
from semeval_reteco.stats import paired_bootstrap

SYSTEMS = ["bge-base-qonly", "hybrid-qonly", "rerank-qonly", "rerank-ft-baseline-qonly", "rerank-ft-qonly",
    "rerank-ft-baseline-fused-qonly", "rerank-ft-fused-qonly"]
COMPARISONS = [
    ("rerank-ft-qonly", "rerank-ft-baseline-qonly", "fine-tuning, same settings (the main question)"),
    ("rerank-ft-qonly", "bge-base-qonly", "fine-tuned re-ranker vs its candidates"),
    ("rerank-ft-baseline-qonly", "bge-base-qonly", "unadapted re-ranker vs its candidates"),
    ("rerank-ft-fused-qonly", "rerank-ft-baseline-fused-qonly", "fine-tuning, hybrid candidates + RRF w=0.7"),
    ("rerank-ft-fused-qonly", "hybrid-qonly", "fine-tuned + RRF vs its candidates"),
    ("rerank-ft-fused-qonly", "rerank-qonly", "fine-tuned base vs the final system (m3)"),
]
OUT = ROOT / "results" / "finetune" / "dev_results.json"


def dev_only(per_topic):
    return {key: scores for key, scores in per_topic.items() if key[1] == "dev"}


def by_depth(results, bucket):
    """Macro nDCG@10 over the domains that have turns of this depth; None if none has."""
    having = {d: r for d, r in results.items() if bucket in r}
    return round(macro(having, bucket)["nDCG@10"], 4) if having else None


def main():
    systems = {s: dev_only(load_metrics(s)) for s in SYSTEMS if (METRICS_DIR / f"{s}.csv").exists()}
    table = {}
    print(f"{'system':<32}{'nDCG@10':>9}  " + " ".join(f"{b:>6}" for b in BUCKETS[1:]))
    for name, per_topic in systems.items():
        results = {d: summarize(s) for (d, _), s in per_topic.items()}
        row = {"all": round(macro(results)["nDCG@10"], 4)} | {b: by_depth(results, b) for b in BUCKETS[1:]}
        table[name] = row
        cells = " ".join("     -" if row[b] is None else f"{row[b]:>6.3f}" for b in BUCKETS[1:])
        print(f"{name:<32}{row['all']:>9.4f}  {cells}")

    comparisons = []
    print()
    for a, b, question in COMPARISONS:
        if a not in systems or b not in systems:
            continue
        diff, low, high = paired_bootstrap(systems[a], systems[b])
        verdict = "A better" if low > 0 else "B better" if high < 0 else "no clear difference"
        comparisons.append({"a": a, "b": b, "question": question, "diff": round(diff, 4),
            "ci95": [round(low, 4), round(high, 4)], "verdict": verdict})
        print(f"{a} - {b}: {diff:+.4f} [{low:+.4f}, {high:+.4f}]  {verdict}  ({question})")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"systems": table, "comparisons": comparisons}, indent=2) + "\n", encoding="utf-8")
    print(f"\n-> {OUT}")


if __name__ == "__main__":
    main()
