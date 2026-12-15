"""Final cross-encoder system: hybrid q-only candidates -> fine-tuned bge-reranker-v2-m3 -> fused with the candidates.

Run: uv run python scripts/predict.py --split test   (GPU: ~2 min on an H100 for 858 turns)

    cands    = rrf([bm25-qonly, bge-base-qonly], [0.4, 0.6], k=10)   weights and k tuned on train (run_fusion.py)
    reranked = fine-tuned m3 over the top 100, all earlier questions, 1024 tokens per pair
    final    = fuse(cands, reranked, 0.7)                             dev nDCG@10 0.5194

Only earlier questions are used (no gold answers), so it runs on test as on dev. The model is the private
reteco-team/reranker-m3-ft (hf auth login first) or a local copy (--model). The ReasonRank step on top
(scripts/run_llm_rerank.py, dev 0.553) needs a 7B LLM and is left out here.
Writes results/predict/<split>/<domain>.run; when the split has qrels, also prints macro nDCG@10.
"""
import argparse

from semeval_reteco.bm25 import Bm25, run_bm25
from semeval_reteco.config import DATA_DIR, DOMAINS, ROOT
from semeval_reteco.data import load_corpus, load_qrels, load_turns
from semeval_reteco.embeddings import run_dense
from semeval_reteco.evaluate import macro, summarize, topic_scores, write_run
from semeval_reteco.fusion import rrf
from semeval_reteco.rerank import fuse, load_reranker, rerank_run

OUT = ROOT / "results" / "predict"
MODEL = "reteco-team/reranker-m3-ft"
TAG = "reteco-hybrid-m3ft"


def predict(domain, turns, model):
    cands = rrf([run_bm25(Bm25(domain), turns, "qonly"), run_dense("bge-base", domain, turns, "qonly")],
        [0.4, 0.6], k=10)
    needed = {d for docs in cands.values() for d in docs}
    texts = {d: x for d, x in zip(*load_corpus(domain)) if d in needed}
    reranked = rerank_run(cands, turns, texts, model, mode="q-all", budget=10**6, depth=100, batch_size=64)
    return fuse(cands, reranked, 0.7)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="test", help="reads benchmark_<split>.json of every domain")
    parser.add_argument("--model", default=MODEL, help="Hugging Face id or local folder of the fine-tuned m3")
    args = parser.parse_args()

    model = load_reranker(args.model, max_length=1024)
    results = {}
    for domain in DOMAINS:
        turns = load_turns(domain, args.split)
        run = predict(domain, turns, model)
        write_run(OUT / args.split / f"{domain}.run", run, TAG)
        if (DATA_DIR / domain / f"qrels_{args.split}.txt").exists():
            results[domain] = summarize(topic_scores(run, load_qrels(domain, args.split)))
        print(f"{domain}: {len(turns)} turns", flush=True)
    if results:
        print(f"macro nDCG@10 over {len(results)} domains: {macro(results)['nDCG@10']:.4f}")


if __name__ == "__main__":
    main()
