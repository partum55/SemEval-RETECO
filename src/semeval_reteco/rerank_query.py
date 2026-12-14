"""The query text a cross-encoder re-ranker reads for a turn.

Shared by re-ranking (scripts/run_rerank.py) and fine-tuning (scripts/train_reranker.py). A fine-tuned model must be
evaluated on exactly the text it was trained on, so change this file only when both sides agree.

Modes (q = earlier questions only, the realistic setting; qa = earlier questions with the dataset's gold answers):
    current    the current question alone
    q-last2    + the last 2 earlier questions
    q-all      + all earlier questions
    qa-last2   + the last 2 earlier question-answer pairs
    qa-all     + all earlier question-answer pairs

The text has the same shape as queries.build_query: "question" + LABEL + one line per earlier turn, oldest first.
`budget` caps the whole query in tokens of the re-ranker's tokenizer: earlier turns are dropped whole, oldest first,
until the query fits. The current question is never cut, even when it alone is longer than the budget.
"""
from functools import cache

from semeval_reteco.queries import LABEL

BASE_MODEL = "BAAI/bge-reranker-base"  # its tokenizer counts the budget; fine-tuning starts from this model
MAX_LENGTH = 512  # tokens for the whole (query, document) pair, in re-ranking and in fine-tuning
MODES = ("current", "q-last2", "q-all", "qa-last2", "qa-all")
DEFAULT_MODE = "q-all"
DEFAULT_BUDGET = 256


@cache
def load_tokenizer(name=BASE_MODEL):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(name)


def count_tokens(tokenizer, text):
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


def history_lines(turn, mode):
    if mode == "current":
        return []
    if mode.startswith("qa-"):
        lines = [f"Q: {q}\nA: {a}" for q, a in turn["prev_qa"]]
    else:
        lines = [f"Q: {q}" for q in turn["prev_queries"]]
    return lines[-2:] if mode.endswith("last2") else lines


def build_rerank_query(turn, mode=DEFAULT_MODE, budget=DEFAULT_BUDGET, tokenizer=None):
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}, expected one of {MODES}")
    if budget < 1:
        raise ValueError(f"budget must be >= 1, got {budget}")
    lines = history_lines(turn, mode)
    if not lines:
        return turn["query"]

    tokenizer = tokenizer or load_tokenizer()
    for start in range(len(lines)):
        text = turn["query"] + LABEL + "\n".join(lines[start:])
        if count_tokens(tokenizer, text) <= budget:
            return text
    return turn["query"]
