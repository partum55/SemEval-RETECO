"""Fine-tunes bge-reranker-base on the mined pairs and picks the best checkpoint on held-out train conversations.

Run (after scripts/mine_negatives.py):
    uv run --with datasets --with accelerate python scripts/train_reranker.py [--push-to reteco-team/reranker-ft]
    smoke test: add --max-steps 100 --eval-steps 50

Checkpoints are saved every --eval-steps steps. After training, the base model (step 0) and every checkpoint
re-rank the top --eval-depth candidates of the held-out turns (data/finetune/val_qids.txt) with the same code as
scripts/run_rerank.py (rerank.rerank_run), and the checkpoint with the best macro nDCG@10 is copied to
<out>/best and optionally pushed to Hugging Face. Dev is never used here.
Writes results/finetune/train_log.json (settings, loss curve, validation nDCG@10 of every checkpoint).
"""
import argparse
import json
import shutil
import time
from pathlib import Path

from semeval_reteco.config import DOMAINS, ROOT
from semeval_reteco.data import load_corpus, load_qrels, load_turns
from semeval_reteco.evaluate import BUCKETS, macro, read_run, summarize, topic_scores
from semeval_reteco.finetune import SEED, read_qids
from semeval_reteco.rerank import rerank_run
from semeval_reteco.rerank_query import BASE_MODEL, DEFAULT_BUDGET, DEFAULT_MODE, MAX_LENGTH, MODES

RUNS_DIR = ROOT / "results" / "runs"
MIN_GAIN = 0.005  # validation nDCG@10 a checkpoint must add over step 0 to count as an improvement


def pick_precision(choice, torch):
    if choice != "auto":
        return choice
    if not torch.cuda.is_available():
        return "fp32"
    return "bf16" if torch.cuda.get_device_capability()[0] >= 8 else "fp16"


def load_pairs(path):
    query, document, label = [], [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            query.append(row["query"])
            document.append(row["document"])
            label.append(float(row["label"]))
    return {"query": query, "document": document, "label": label}


def load_validation(val_path, first_stage, depth):
    """Held-out turns, their qrels, candidate runs and the texts of the candidates, by domain."""
    wanted = read_qids(val_path)
    val = {}
    for domain in DOMAINS:
        turns = [t for t in load_turns(domain, "train") if (domain, t["qid"]) in wanted]
        if not turns:
            continue
        qids = {t["qid"] for t in turns}
        qrels = {q: r for q, r in load_qrels(domain, "train").items() if q in qids}
        full = read_run(RUNS_DIR / domain / f"train_{first_stage}.run")
        run = {q: full.get(q, {}) for q in qids}
        needed = {d for docs in run.values() for d in sorted(docs, key=lambda d: -docs[d])[:depth]}
        ids, texts = load_corpus(domain)
        val[domain] = (turns, qrels, run, {d: x for d, x in zip(ids, texts) if d in needed})
    return val


def validate(model, val, mode, budget, depth, batch_size):
    results = {}
    for domain, (turns, qrels, run, texts) in val.items():
        out = rerank_run(run, turns, texts, model, mode, budget, depth, batch_size)
        results[domain] = summarize(topic_scores(out, qrels))
    by_depth = {}
    for b in BUCKETS[1:]:
        scores = [r[b]["nDCG@10"] for r in results.values() if b in r]
        by_depth[b] = round(sum(scores) / len(scores), 4) if scores else None
    return round(macro(results)["nDCG@10"], 4), by_depth


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", default=str(ROOT / "data" / "finetune" / "train_pairs.jsonl"))
    parser.add_argument("--val-qids", default=str(ROOT / "data" / "finetune" / "val_qids.txt"))
    parser.add_argument("--first-stage", default="bge-base-qonly", help="candidates for validation (train split)")
    parser.add_argument("--base-model", default=BASE_MODEL)
    parser.add_argument("--mode", default=DEFAULT_MODE, choices=MODES, help="must match mine_negatives.py")
    parser.add_argument("--budget", type=int, default=DEFAULT_BUDGET, help="must match mine_negatives.py")
    parser.add_argument("--out", default=str(ROOT / "data" / "finetune" / "model"))
    parser.add_argument("--log", default=str(ROOT / "results" / "finetune" / "train_log.json"))
    parser.add_argument("--epochs", type=float, default=1)
    parser.add_argument("--max-steps", type=int, default=-1, help="stop early, e.g. 100 for a smoke test")
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup", type=float, default=0.1, help="warmup share of the steps")
    parser.add_argument("--batch-size", type=int, default=16, help="pairs per device step")
    parser.add_argument("--grad-accum", type=int, default=2, help="effective batch = batch-size x grad-accum")
    parser.add_argument("--precision", default="auto", choices=["auto", "fp16", "bf16", "fp32"])
    parser.add_argument("--eval-steps", type=int, default=250, help="checkpoint (and later validation) interval")
    parser.add_argument("--eval-depth", type=int, default=50)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--push-to", help="Hugging Face repo for the best checkpoint, e.g. reteco-team/reranker-ft")
    args = parser.parse_args()

    import torch
    from datasets import Dataset
    from sentence_transformers.cross_encoder import CrossEncoder, CrossEncoderTrainer, CrossEncoderTrainingArguments
    from sentence_transformers.cross_encoder.losses import BinaryCrossEntropyLoss

    precision = pick_precision(args.precision, torch)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    out = Path(args.out)
    if (out / "checkpoints").exists():  # checkpoints of an earlier run must not be validated with this one
        shutil.rmtree(out / "checkpoints")
    print(f"device {gpu}, precision {precision}", flush=True)

    pairs = load_pairs(args.pairs)
    train = Dataset.from_dict(pairs)
    print(f"{len(train)} training pairs, {int(sum(pairs['label']))} positive", flush=True)

    model = CrossEncoder(args.base_model, num_labels=1, max_length=MAX_LENGTH, device=device)
    training_args = CrossEncoderTrainingArguments(
        output_dir=str(out / "checkpoints"),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup,  # a float below 1 is a share of the steps (transformers v5)
        lr_scheduler_type="linear",
        fp16=precision == "fp16",
        bf16=precision == "bf16",
        save_strategy="steps",
        save_steps=args.eval_steps,
        save_only_model=True,
        logging_steps=25,
        seed=SEED,
        report_to="none",
    )
    trainer = CrossEncoderTrainer(model=model, args=training_args, train_dataset=train,
        loss=BinaryCrossEntropyLoss(model))
    start = time.time()
    trainer.train()
    train_seconds = round(time.time() - start)
    steps = trainer.state.global_step
    history = [{"step": e["step"], "loss": round(e["loss"], 4)} for e in trainer.state.log_history if "loss" in e]
    final = out / "checkpoints" / f"checkpoint-{steps}"
    if not final.exists():
        model.save_pretrained(str(final))
    print(f"trained {steps} steps in {train_seconds}s", flush=True)
    del trainer, model
    torch.cuda.empty_cache()

    val = load_validation(args.val_qids, args.first_stage, args.eval_depth)
    candidates = [(0, args.base_model)] + sorted(
        (int(p.name.split("-")[1]), str(p)) for p in (out / "checkpoints").glob("checkpoint-*"))
    curve = []
    for step, path in candidates:
        cand = CrossEncoder(path, num_labels=1, max_length=MAX_LENGTH, device=device)
        ndcg, by_depth = validate(cand, val, args.mode, args.budget, args.eval_depth, args.eval_batch_size)
        curve.append({"step": step, "path": path, "ndcg@10": ndcg, "by_depth": by_depth})
        print(f"validation step {step}: nDCG@10 {ndcg}  by depth {by_depth}", flush=True)
        del cand
        torch.cuda.empty_cache()

    base = curve[0]["ndcg@10"]
    best = max(curve[1:], key=lambda c: c["ndcg@10"])
    improved = best["ndcg@10"] >= base + MIN_GAIN
    best_dir = out / "best"
    if best_dir.exists():
        shutil.rmtree(best_dir)
    shutil.copytree(best["path"], best_dir)
    print(f"best: step {best['step']} nDCG@10 {best['ndcg@10']} vs step 0 {base}: "
        f"{'improved' if improved else 'NOT improved'} (threshold +{MIN_GAIN})", flush=True)

    pushed = None
    if args.push_to:
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(args.push_to, repo_type="model", private=True, exist_ok=True)
        api.upload_folder(folder_path=str(best_dir), repo_id=args.push_to, repo_type="model",
            commit_message=f"bge-reranker-base fine-tuned on RECOR train, step {best['step']}")
        pushed = args.push_to
        print(f"pushed {best_dir} to {pushed}", flush=True)

    log = {"settings": {k: v for k, v in vars(args).items()}, "precision": precision, "gpu": gpu,
        "pairs": len(train), "steps": steps, "train_seconds": train_seconds,
        "loss": history,
        "validation": [{k: v for k, v in c.items() if k != "path"} for c in curve],
        "best_step": best["step"], "improved": improved, "min_gain": MIN_GAIN, "pushed_to": pushed}
    Path(args.log).parent.mkdir(parents=True, exist_ok=True)
    Path(args.log).write_text(json.dumps(log, indent=2) + "\n", encoding="utf-8")
    print(f"log -> {args.log}")


if __name__ == "__main__":
    main()
