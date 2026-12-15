"""Fusion on hand-made runs: no data, no models."""
import pytest

from semeval_reteco.fusion import rrf

A = {"q1": {"a": 3.0, "b": 2.0, "c": 1.0}}
B = {"q1": {"c": 9.0, "d": 8.0, "a": 7.0}}


def order(run, qid="q1"):
    return list(run[qid])


def test_one_sided_weights_give_back_that_run():
    assert order(rrf([A, B], [1, 0]))[:3] == ["a", "b", "c"]
    assert order(rrf([A, B], [0, 1]))[:3] == ["c", "d", "a"]


def test_formula_by_hand():
    # k=1: a = 1/2 + 1/4, c = 1/4 + 1/2 (tie, a is first in A), b = 1/3 from A, d = 1/3 from B
    assert order(rrf([A, B], k=1)) == ["a", "c", "b", "d"]
    # weights 0.9/0.1: a = .45 + .025, b = .3, c = .225 + .05, d = .1/3
    assert order(rrf([A, B], [0.9, 0.1], k=1)) == ["a", "b", "c", "d"]
    assert order(rrf([A, B], [0.1, 0.9], k=1)) == ["c", "d", "a", "b"]


def test_a_doc_missing_from_one_run_keeps_the_other_runs_points():
    fused = order(rrf([A, B]))  # b: 1/62 from A only, d: 1/62 from B only
    assert {"b", "d"} <= set(fused)
    assert fused.index("b") < fused.index("d")  # same points, b is in the first run


def test_ties_follow_the_first_run_then_the_second():
    swapped = {"q1": {"b": 3.0, "a": 2.0}}
    assert order(rrf([{"q1": {"a": 3.0, "b": 2.0}}, swapped]))[:2] == ["a", "b"]
    assert order(rrf([swapped, {"q1": {"a": 3.0, "b": 2.0}}]))[:2] == ["b", "a"]
    assert order(rrf([{"q1": {"x": 1.0}}, {"q1": {"y": 1.0}}, {"q1": {"z": 1.0}}])) == ["x", "y", "z"]


def test_equal_input_scores_keep_the_dict_order():
    assert order(rrf([{"q1": {"b": 1.0, "a": 1.0}}])) == ["b", "a"]


def test_depth_cuts_the_inputs_before_fusion():
    assert set(order(rrf([A, B], depth=1))) == {"a", "c"}


def test_scores_strictly_decrease_and_qids_come_from_the_first_run():
    fused = rrf([A, {"q1": B["q1"], "q2": {"z": 1.0}}])
    assert list(fused) == ["q1"]
    scores = list(fused["q1"].values())
    assert all(x > y for x, y in zip(scores, scores[1:]))


def test_a_qid_missing_from_a_later_run_uses_the_first_run_alone():
    assert order(rrf([A, {}])) == ["a", "b", "c"]


def test_weights_must_match_runs():
    with pytest.raises(ValueError):
        rrf([A, B], [1.0])
