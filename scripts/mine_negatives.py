"""Hard negatives and training pairs for fine-tuning the re-ranker, from the TRAIN split only.

Run: uv run python scripts/mine_negatives.py [--first-stage bge-base-qonly] [--mode q-all] [--budget 256]

Needs results/runs/<domain>/train_<first-stage>.run (scripts/run_dense.py --model bge-base --variants qonly).
Whole conversations are held out for validation (10%, seed 0). Writes:
  data/finetune/train_pairs.jsonl   one row per (query, document, label), documents as text, ready for training
  data/finetune/val_qids.txt        held-out turns as "domain<TAB>qid" (the format of run_rerank.py --qids-file)
  results/finetune/mining_stats.json
The query text comes from rerank_query.build_rerank_query, the text the re-ranker reads at evaluation time.
"""
import argparse
import json
import random
from pathlib import Path

from semeval_reteco.config import DOMAINS, ROOT
from semeval_reteco.data import load_corpus, load_qrels, load_turns
from semeval_reteco.evaluate import read_run
from semeval_reteco.finetune import (
    MAX_JACCARD,
    MAX_NEGATIVES,
    NEGATIVES_PER_GROUP,
    POSITIVES_PER_TURN,
    SEED,
    VAL_FRACTION,
    make_groups,
    mine_negatives,
    positives_of,
    ranked_ids,
    split_conversations,
    word_set,
)
from semeval_reteco.rerank_query import DEFAULT_BUDGET, DEFAULT_MODE, MODES, build_rerank_query, load_tokenizer

RUNS_DIR = ROOT / "results" / "runs"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--first-stage", default="bge-base-qonly", help="candidate run on train to mine from")
    parser.add_argument("--mode", default=DEFAULT_MODE, choices=MODES)
    parser.add_argument("--budget", type=int, default=DEFAULT_BUDGET)
    parser.add_argument("--depth", type=int, default=100, help="first-stage candidates searched for negatives")
    parser.add_argument("--out", default=str(ROOT / "data" / "finetune"))
    parser.add_argument("--stats", default=str(ROOT / "results" / "finetune" / "mining_stats.json"))
    args = parser.parse_args()

    turns = {d: load_turns(d, "train") for d in DOMAINS}
    val_convs = split_conversations([(d, t["conv_id"]) for d in DOMAINS for t in turns[d]], VAL_FRACTION, SEED)
    tokenizer = load_tokenizer()
    rng = random.Random(SEED)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stats = {"first_stage": args.first_stage, "mode": args.mode, "budget": args.budget, "depth": args.depth,
        "max_negatives": MAX_NEGATIVES, "max_jaccard": MAX_JACCARD, "positives_per_turn": POSITIVES_PER_TURN,
        "negatives_per_group": NEGATIVES_PER_GROUP, "val_fraction": VAL_FRACTION, "seed": SEED,
        "conversations": len({(d, t["conv_id"]) for d in DOMAINS for t in turns[d]}),
        "val_conversations": len(val_convs), "train_turns": 0, "val_turns": 0, "skipped_no_positive": 0,
        "skipped_no_negative": 0, "negatives": 0, "near_duplicates_dropped": 0, "rows": 0, "positive_rows": 0,
        "by_domain": {}}

    with open(out / "train_pairs.jsonl", "w", encoding="utf-8") as pairs, \
            open(out / "val_qids.txt", "w", encoding="utf-8") as val:
        for domain in DOMAINS:
            qrels = load_qrels(domain, "train")
            run = read_run(RUNS_DIR / domain / f"train_{args.first_stage}.run")
            ids, texts = load_corpus(domain)
            text_of = dict(zip(ids, texts))
            rows_before = stats["rows"]
            for t in turns[domain]:
                if (domain, t["conv_id"]) in val_convs:
                    val.write(f"{domain}\t{t['qid']}\n")
                    stats["val_turns"] += 1
                    continue
                positives = [p for p in positives_of(qrels.get(t["qid"], {})) if p in text_of]
                if not positives:
                    stats["skipped_no_positive"] += 1
                    continue
                ranked = ranked_ids(run.get(t["qid"], {}), args.depth)
                words = {d: word_set(text_of[d]) for d in set(ranked) | set(positives)}
                negatives, dropped = mine_negatives(ranked, positives, words)
                stats["near_duplicates_dropped"] += dropped
                if not negatives:
                    stats["skipped_no_negative"] += 1
                    continue
                query = build_rerank_query(t, args.mode, args.budget, tokenizer)
                rows = make_groups(query, positives, negatives, rng)
                for q, doc, label in rows:
                    pairs.write(json.dumps({"query": q, "document": text_of[doc], "label": label,
                        "domain": domain, "qid": t["qid"], "doc_id": doc}, ensure_ascii=False) + "\n")
                stats["train_turns"] += 1
                stats["negatives"] += len(negatives)
                stats["rows"] += len(rows)
                stats["positive_rows"] += sum(label for _, _, label in rows)
            stats["by_domain"][domain] = stats["rows"] - rows_before
            print(f"{domain}: {stats['by_domain'][domain]} rows", flush=True)

    stats["mean_negatives_per_turn"] = round(stats["negatives"] / max(stats["train_turns"], 1), 2)
    Path(args.stats).parent.mkdir(parents=True, exist_ok=True)
    Path(args.stats).write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in stats.items() if k != "by_domain"}, indent=2))


if __name__ == "__main__":
    main()
