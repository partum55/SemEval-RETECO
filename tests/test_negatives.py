import random

from semeval_reteco.finetune import (
    jaccard,
    make_groups,
    mine_negatives,
    positives_of,
    ranked_ids,
    read_qids,
    split_conversations,
    word_set,
)


def words(docs):
    return {d: word_set(text) for d, text in docs.items()}


def test_word_set_and_jaccard():
    assert word_set("The cat, the CAT!") == {"the", "cat"}
    assert jaccard({"a", "b"}, {"b", "c"}) == 1 / 3
    assert jaccard(set(), set()) == 0.0


def test_positives_are_the_relevant_docs_only():
    assert positives_of({"d2": 1, "d1": 2, "d3": 0}) == ["d1", "d2"]


def test_ranked_ids_by_score_with_ties_in_given_order():
    assert ranked_ids({"a": 1.0, "b": 3.0, "c": 3.0, "d": 2.0}) == ["b", "c", "d", "a"]
    assert ranked_ids({"a": 1.0, "b": 3.0}, depth=1) == ["b"]


def test_negatives_never_contain_positives_and_keep_rank_order():
    docs = {"p": "relevant answer about drones", "n1": "batteries and chargers", "n2": "propeller balance",
        "n3": "weather and wind"}
    negatives, dropped = mine_negatives(["n1", "p", "n2", "n3"], ["p"], words(docs))
    assert negatives == ["n1", "n2", "n3"]
    assert dropped == 0


def test_near_duplicates_of_a_positive_are_dropped():
    docs = {"p": "oil on the motor bearings keeps dirt out", "dup": "oil on the motor bearings keeps the dirt out",
        "n": "how to fly in strong wind"}
    negatives, dropped = mine_negatives(["dup", "n"], ["p"], words(docs))
    assert negatives == ["n"]
    assert dropped == 1


def test_at_most_max_negatives():
    docs = {f"n{i}": f"text {i}" for i in range(10)} | {"p": "positive"}
    negatives, _ = mine_negatives([f"n{i}" for i in range(10)], ["p"], words(docs), max_negatives=4)
    assert negatives == ["n0", "n1", "n2", "n3"]


def test_groups_are_one_positive_and_seven_negatives():
    rows = make_groups("q", ["p1", "p2"], [f"n{i}" for i in range(30)], random.Random(0))
    assert len(rows) == 16
    assert [label for _, _, label in rows].count(1) == 2
    for start in (0, 8):
        group = rows[start:start + 8]
        assert group[0][2] == 1 and all(label == 0 for _, _, label in group[1:])
        assert len({doc for _, doc, _ in group}) == 8


def test_at_most_three_positives_a_turn_and_short_negative_lists():
    rows = make_groups("q", [f"p{i}" for i in range(5)], ["n1", "n2"], random.Random(0))
    assert [label for _, _, label in rows].count(1) == 3
    assert len(rows) == 3 * 3


def test_no_rows_without_positives_or_negatives():
    assert make_groups("q", [], ["n"], random.Random(0)) == []
    assert make_groups("q", ["p"], [], random.Random(0)) == []


def test_split_holds_out_whole_conversations_reproducibly():
    convs = [("biology", f"c{i}") for i in range(50)] + [("law", f"c{i}") for i in range(50)]
    val = split_conversations(convs + convs)  # repeated keys, as when listing every turn
    assert len(val) == 10
    assert val <= set(convs)
    assert split_conversations(list(reversed(convs))) == val
    assert split_conversations(convs, seed=1) != val
    assert split_conversations([("law", "c0")]) == {("law", "c0")}
    assert split_conversations([]) == set()


def test_read_qids(tmp_path):
    path = tmp_path / "qids.txt"
    path.write_text("biology\tex_1_turn_1\nlaw\tex_1_turn_1\n\n", encoding="utf-8")
    assert read_qids(path) == {("biology", "ex_1_turn_1"), ("law", "ex_1_turn_1")}
