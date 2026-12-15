"""Training data for fine-tuning the cross-encoder re-ranker: hard negatives, groups, a held-out split.

Pure functions only (no torch, no files), so they are tested without data or models. The scripts that use them:
scripts/mine_negatives.py writes the training pairs, scripts/train_reranker.py trains on them.

Choices (see the plan, section "Налаштування й числа"):
- negatives come from the first-stage top 100 of the TRAIN split only, never from dev;
- a candidate that is not in the qrels but nearly repeats a relevant document (word Jaccard > 0.8) is dropped,
  because RECOR has many near-duplicate passages and such a "negative" would teach the model the wrong thing;
- the validation split holds out whole conversations, so no turn of a validation conversation is trained on;
- each group is 1 positive + 7 negatives, with at most 3 positives a turn so long qrels lists do not dominate.
"""
import random
import re

MAX_NEGATIVES = 30
MAX_JACCARD = 0.8
POSITIVES_PER_TURN = 3
NEGATIVES_PER_GROUP = 7
VAL_FRACTION = 0.1
SEED = 0

WORD = re.compile(r"\w+")


def word_set(text):
    return set(WORD.findall(text.lower()))


def jaccard(a, b):
    """Jaccard similarity of two word sets; 0 when both are empty."""
    union = len(a | b)
    return len(a & b) / union if union else 0.0


def positives_of(qrels_turn):
    """Relevant doc ids of one turn ({doc_id: grade}), in a fixed order."""
    return sorted(d for d, rel in qrels_turn.items() if rel > 0)


def ranked_ids(docs, depth=100):
    """{doc_id: score} -> doc ids by descending score, equal scores in the given order; the top `depth`."""
    return sorted(docs, key=lambda d: -docs[d])[:depth]


def mine_negatives(ranked, positives, word_sets, max_negatives=MAX_NEGATIVES, max_jaccard=MAX_JACCARD):
    """Hard negatives of one turn, best-ranked first.

    ranked: candidate doc ids in first-stage order; positives: relevant doc ids;
    word_sets: doc_id -> word set for the positives and the candidates.
    Returns (negatives, number dropped as near-duplicates of a positive).
    """
    positive_ids = set(positives)
    positive_words = [word_sets[p] for p in positives if p in word_sets]
    negatives, dropped = [], 0
    for doc in ranked:
        if len(negatives) == max_negatives:
            break
        if doc in positive_ids:
            continue
        if any(jaccard(word_sets[doc], p) > max_jaccard for p in positive_words):
            dropped += 1
            continue
        negatives.append(doc)
    return negatives, dropped


def make_groups(query, positives, negatives, rng, positives_per_turn=POSITIVES_PER_TURN,
        negatives_per_group=NEGATIVES_PER_GROUP):
    """Training rows (query, doc_id, label) of one turn: for each of up to `positives_per_turn` positives,
    the positive and `negatives_per_group` negatives drawn at random from `negatives` (fewer if it is short)."""
    if not positives or not negatives:
        return []
    picked = positives if len(positives) <= positives_per_turn else rng.sample(positives, positives_per_turn)
    rows = []
    for pos in picked:
        rows.append((query, pos, 1))
        rows += [(query, neg, 0) for neg in rng.sample(negatives, min(negatives_per_group, len(negatives)))]
    return rows


def read_qids(path):
    """Lines "domain<TAB>qid" -> set of (domain, qid) (turn ids are unique only inside a domain)."""
    with open(path, encoding="utf-8") as f:
        return {tuple(line.split()) for line in f if line.strip()}


def split_conversations(conversations, val_fraction=VAL_FRACTION, seed=SEED):
    """conversations: (domain, conv_id) keys -> the set held out for validation (at least one when any exist)."""
    keys = sorted(set(conversations))
    if not keys:
        return set()
    n_val = max(1, round(len(keys) * val_fraction))
    return set(random.Random(seed).sample(keys, n_val))
