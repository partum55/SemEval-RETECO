import pytest

from semeval_reteco.queries import LABEL, build_query
from semeval_reteco.rerank_query import MODES, build_rerank_query, count_tokens

QA = [("q1 one", "a1 one"), ("q2 two", "a2 two"), ("q3 three", "a3 three")]


class WordTokenizer:
    """Stands in for the real tokenizer: one token per whitespace-separated word, no download."""

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": text.split()}


TOK = WordTokenizer()
BIG = 10_000


def make_turn(n_prev, query="current question"):
    prev = QA[:n_prev]
    return {"query": query, "prev_queries": [q for q, _ in prev], "prev_qa": prev}


@pytest.mark.parametrize("mode", MODES)
def test_first_turn_is_just_the_query(mode):
    assert build_rerank_query(make_turn(0), mode, BIG, TOK) == "current question"


def test_current_ignores_history():
    assert build_rerank_query(make_turn(3), "current", BIG, TOK) == "current question"


def test_q_all_has_all_questions_oldest_first_and_no_answers():
    text = build_rerank_query(make_turn(3), "q-all", BIG, TOK)
    assert text == "current question" + LABEL + "Q: q1 one\nQ: q2 two\nQ: q3 three"
    assert "a1" not in text


def test_qa_all_has_question_answer_pairs():
    text = build_rerank_query(make_turn(2), "qa-all", BIG, TOK)
    assert text == "current question" + LABEL + "Q: q1 one\nA: a1 one\nQ: q2 two\nA: a2 two"


def test_last2_keeps_the_last_two_turns():
    text = build_rerank_query(make_turn(3), "q-last2", BIG, TOK)
    assert text == "current question" + LABEL + "Q: q2 two\nQ: q3 three"
    text = build_rerank_query(make_turn(3), "qa-last2", BIG, TOK)
    assert text == "current question" + LABEL + "Q: q2 two\nA: a2 two\nQ: q3 three\nA: a3 three"


def test_without_a_budget_limit_it_matches_the_first_stage_queries():
    turn = make_turn(3)
    turn["gold_history"] = "unused"
    assert build_rerank_query(turn, "q-all", BIG, TOK) == build_query(turn, "qonly")
    assert build_rerank_query(turn, "qa-all", BIG, TOK) == build_query(turn, "history", rebuild=True)


def test_budget_drops_the_oldest_turns_first():
    turn = make_turn(3)
    full = build_rerank_query(turn, "q-all", BIG, TOK)
    text = build_rerank_query(turn, "q-all", count_tokens(TOK, full) - 1, TOK)
    assert text == "current question" + LABEL + "Q: q2 two\nQ: q3 three"


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("budget", [1, 5, 8, 12, 20, 40])
def test_query_fits_the_budget_unless_the_question_alone_is_longer(mode, budget):
    text = build_rerank_query(make_turn(3), mode, budget, TOK)
    assert text.startswith("current question")
    assert count_tokens(TOK, text) <= max(budget, count_tokens(TOK, "current question"))


def test_long_question_is_never_cut():
    question = "word " * 50
    assert build_rerank_query(make_turn(3, query=question), "q-all", 10, TOK) == question


def test_bad_arguments_raise():
    with pytest.raises(ValueError):
        build_rerank_query(make_turn(2), "qonly", BIG, TOK)
    with pytest.raises(ValueError):
        build_rerank_query(make_turn(2), "q-all", 0, TOK)
