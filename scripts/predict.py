"""Final system: hybrid q-only candidates -> bge-reranker-v2-m3 -> fused with the candidates.

Run: uv run python scripts/predict.py --split test   (GPU recommended: ~43k (query, doc) pairs per 858 turns)

    cands    = rrf([bm25-qonly, bge-base-qonly], [0.4, 0.6], k=10)   weights and k tuned on train (run_fusion.py)
    reranked = m3 over the top 50, query q-last2, 128 tokens          chosen on train (results/rerank/)
    final    = fuse(cands, reranked, 0.7)

Only earlier questions are used (no gold answers), so it runs on test as on dev.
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
TAG = "reteco-hybrid-m3"


def predict(domain, turns, model):
    cands = rrf([run_bm25(Bm25(domain), turns, "qonly"), run_dense("bge-base", domain, turns, "qonly")],
        [0.4, 0.6], k=10)
    needed = {d for docs in cands.values() for d in docs}
    texts = {d: x for d, x in zip(*load_corpus(domain)) if d in needed}
    reranked = rerank_run(cands, turns, texts, model, mode="q-last2", budget=128, depth=50, batch_size=32)
    return fuse(cands, reranked, 0.7)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="test", help="reads benchmark_<split>.json of every domain")
    args = parser.parse_args()

    model = load_reranker("m3")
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
