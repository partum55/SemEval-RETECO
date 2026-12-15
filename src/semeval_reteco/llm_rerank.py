"""Listwise re-ranking with a reasoning LLM (ReasonRank-7B): one prompt per turn lists the top passages, the model
thinks and answers with an order like "[3] > [1] > [2]".

Prompt and answer parsing are copied from github.com/8421BCD/ReasonRank (listwise_prompt_r1.toml, utils.py,
rerank/rankllm.py). Used by scripts/run_llm_rerank.py.
"""
import re

MODEL = "liuwenhan/reasonrank-7B"
SYSTEM = ("You are RankLLM, an intelligent assistant that can rank passages based on their relevance to the query. "
    "Given a query and a passage list, you first thinks about the reasoning process in the mind and then provides the "
    "answer (i.e., the reranked passage list). The reasoning process and answer are enclosed within <think> </think> "
    "and <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think> "
    "<answer> answer here </answer>.")


def no_ids(text):
    return re.sub(r"\[(\d+)\]", r"(\1)", text)


def prompt(tokenizer, query, passages, max_doc_tokens=512):
    """The chat prompt for one turn; each passage is cut to max_doc_tokens tokens of the LLM's tokenizer."""
    from ftfy import fix_text

    query, n = no_ids(query).strip(), len(passages)
    body = (f"I will provide you with {n} passages, each indicated by a numerical identifier []. Rank the passages "
        f"based on their relevance to the search query: {query}.\n\n")
    for i, p in enumerate(passages, 1):
        p = tokenizer.convert_tokens_to_string(tokenizer.tokenize(fix_text(p.strip()))[:max_doc_tokens])
        body += f"[{i}] {no_ids(p)}\n"
    body += (f"Search Query: {query}.\nRank the {n} passages above based on their relevance to the search query. All "
        "the passages should be included and listed using identifiers, in descending order of relevance. The format of "
        "the answer should be [] > [], e.g., [2] > [1].")
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": body}]
    return fix_text(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))


def parse_order(text, n):
    """-> (0-based order of all n passages, parsed?). Duplicates and unknown ids are dropped, passages the answer
    forgot go last in their old order; without an <answer> (e.g. cut off) the old order is kept."""
    text = text.lower()
    if "<answer>" not in text:
        return list(range(n)), False
    found = [int(x) - 1 for x in re.findall(r"\d+", text.split("<answer>")[-1].split("</answer>")[0])]
    found = [x for x in dict.fromkeys(found) if 0 <= x < n]
    return found + [x for x in range(n) if x not in found], bool(found)
