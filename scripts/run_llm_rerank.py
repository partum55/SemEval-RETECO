"""Re-orders the top 20 of a re-ranked run with ReasonRank-7B (listwise, one pass per turn), dev split.

Run (a GPU with >= 40 GB; vLLM only for this script):
    uv run --with vllm==0.35.0 --with ftfy python scripts/run_llm_rerank.py --first-stage rerank-m3ft-qonly \\
        --name rerank-rr-qonly

Query: the question and all earlier questions (q-all, no gold answers). The paper slides a window over the top 100,
about 9 times the cost; here the LLM sees the top 20 once and the rest keep their order. An answer without a readable
ranking keeps the first-stage order. Greedy decoding (temperature 0), so a rerun gives the same run.
Writes results/runs/<domain>/<split>_<name>.run and results/metrics/<name>.csv.
"""
import argparse
import time

from semeval_reteco.config import DOMAINS, ROOT
from semeval_reteco.data import load_corpus, load_qrels, load_turns
from semeval_reteco.evaluate import macro, read_run, save_metrics, summarize, topic_scores, write_run
from semeval_reteco.llm_rerank import MODEL, parse_order, prompt
from semeval_reteco.rerank import first_stage_order
from semeval_reteco.rerank_query import build_rerank_query

RUNS_DIR = ROOT / "results" / "runs"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--first-stage", required=True, help="a re-ranked run, e.g. rerank-m3ft-qonly")
    parser.add_argument("--name", required=True)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--split", default="dev")
    parser.add_argument("--top", type=int, default=20)
    parser.add_argument("--max-tokens", type=int, default=3172, help="for the thinking and the answer")
    args = parser.parse_args()

    from vllm import LLM, SamplingParams

    llm = LLM(model=args.model, max_model_len=16384, gpu_memory_utilization=0.9)
    tokenizer = llm.get_tokenizer()
    jobs, prompts = [], []
    for domain in DOMAINS:
        run = read_run(RUNS_DIR / domain / f"{args.split}_{args.first_stage}.run")
        ids, texts = load_corpus(domain)
        texts = dict(zip(ids, texts))
        for t in load_turns(domain, args.split):
            ranked = first_stage_order(run[t["qid"]])
            query = build_rerank_query(t, "q-all", budget=10**6)  # all earlier questions, never cut
            jobs.append((domain, t["qid"], ranked))
            prompts.append(prompt(tokenizer, query, [texts[d] for d in ranked[:args.top]]))

    start = time.time()
    outs = llm.generate(prompts, SamplingParams(temperature=0, max_tokens=args.max_tokens))
    runs, unparsed = {d: {} for d in DOMAINS}, 0
    for (domain, qid, ranked), out in zip(jobs, outs):
        order, parsed = parse_order(out.outputs[0].text, min(args.top, len(ranked)))
        unparsed += not parsed
        docs = [ranked[i] for i in order] + ranked[args.top:]
        runs[domain][qid] = {d: float(len(docs) - i) for i, d in enumerate(docs)}

    per_topic = {}
    for domain, run in runs.items():
        write_run(RUNS_DIR / domain / f"{args.split}_{args.name}.run", run, args.name)
        per_topic[domain, args.split] = topic_scores(run, load_qrels(domain, args.split))
    save_metrics(args.name, per_topic)
    m = macro({d: summarize(per_topic[d, args.split]) for d in DOMAINS})
    print(f"{args.name}: {len(jobs)} turns, {time.time() - start:.0f}s, {unparsed} without a readable ranking, "
        f"{args.split} nDCG@10 {m['nDCG@10']:.4f}")


if __name__ == "__main__":
    main()
