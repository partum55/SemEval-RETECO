"""Re-ranking with a stand-in model: no data, no downloads, no GPU."""
import pytest

from semeval_reteco.evaluate import read_run, write_run
from semeval_reteco.rerank import (
    fuse,
    predict,
    rerank,
    rerank_run,
    resolve,
    sample_subset,
    short_name,
)


class StubModel:
    """Scores a pair by the number in the document's first word ("s3 ..." -> 3.0); counts the pairs it scored."""

    def __init__(self):
        self.calls = 0
        self.batches = []

    def predict(self, pairs, batch_size=64, show_progress_bar=False, activation_fn=None):
        self.calls += len(pairs)
        self.batches.append(list(pairs))
        return [float(doc.split()[0][1:]) for _, doc in pairs]


def turn(qid, query="question"):
    return {"qid": qid, "domain": "biology", "query": query, "prev_queries": [], "prev_qa": []}


def first_stage(n, qid="c1_turn_1"):
    """n candidates d0..d(n-1), d0 ranked first."""
    return {qid: {f"d{i}": float(n - i) for i in range(n)}}


def test_rerank_sorts_by_score_and_ties_keep_the_given_order():
    docs = [("a", "s1"), ("b", "s5"), ("c", "s1"), ("d", "s3")]
    assert [d for d, _ in rerank(StubModel(), "q", docs)] == ["b", "d", "a", "c"]


def test_predict_returns_scores_in_input_order():
    pairs = [("q", "s1"), ("a much longer query", "s2"), ("q", "s3 with a longer document")]
    model = StubModel()
    assert predict(model, pairs, 2) == [1.0, 2.0, 3.0]
    assert model.batches[0][0] == pairs[2]  # the longest pair goes first


def test_rerank_run_reorders_only_the_top_depth():
    run = first_stage(6)
    texts = {"d0": "s1", "d1": "s9", "d2": "s5", "d3": "s0", "d4": "s99", "d5": "s100"}
    out = rerank_run(run, [turn("c1_turn_1")], texts, StubModel(), mode="current", depth=3)
    assert list(out["c1_turn_1"]) == ["d1", "d2", "d0", "d3", "d4", "d5"]


def test_rerank_run_keeps_the_candidate_set_and_scores_strictly_decrease():
    run = first_stage(10)
    texts = {f"d{i}": f"s{(i * 7) % 10}" for i in range(10)}
    out = rerank_run(run, [turn("c1_turn_1")], texts, StubModel(), mode="current", depth=5)["c1_turn_1"]
    assert set(out) == set(run["c1_turn_1"])
    scores = list(out.values())
    assert all(a > b for a, b in zip(scores, scores[1:]))


def test_ties_keep_the_first_stage_order():
    run = {"c1_turn_1": {"x": 3.0, "y": 2.0, "z": 1.0}}
    texts = {"x": "s1", "y": "s1", "z": "s1"}
    out = rerank_run(run, [turn("c1_turn_1")], texts, StubModel(), mode="current", depth=3)
    assert list(out["c1_turn_1"]) == ["x", "y", "z"]


def test_first_stage_order_comes_from_scores_not_dict_order():
    run = {"c1_turn_1": {"low": 1.0, "high": 2.0}}
    out = rerank_run(run, [turn("c1_turn_1")], {"low": "s0", "high": "s0"}, StubModel(), mode="current", depth=1)
    assert list(out["c1_turn_1"]) == ["high", "low"]


def test_depth_larger_than_the_candidates_and_turns_missing_from_the_run():
    run = first_stage(3)
    texts = {"d0": "s1", "d1": "s2", "d2": "s3"}
    out = rerank_run(run, [turn("c1_turn_1"), turn("c9_turn_1")], texts, StubModel(), mode="current", depth=100)
    assert list(out) == ["c1_turn_1"]
    assert list(out["c1_turn_1"]) == ["d2", "d1", "d0"]


def test_only_the_given_turns_are_reranked():
    run = {**first_stage(2, "c1_turn_1"), **first_stage(2, "c2_turn_1")}
    model = StubModel()
    out = rerank_run(run, [turn("c2_turn_1")], {"d0": "s0", "d1": "s1"}, model, mode="current", depth=2)
    assert list(out) == ["c2_turn_1"]
    assert model.calls == 2


def test_order_survives_write_and_read(tmp_path):
    run = first_stage(5)
    texts = {"d0": "s2", "d1": "s4", "d2": "s0", "d3": "s3", "d4": "s1"}
    out = rerank_run(run, [turn("c1_turn_1")], texts, StubModel(), mode="current", depth=5)
    write_run(tmp_path / "x.run", out, "x")
    assert list(read_run(tmp_path / "x.run")["c1_turn_1"]) == list(out["c1_turn_1"])

def test_fuse_weight_zero_and_one_give_the_two_runs():
    first = {"q": {"a": 3.0, "b": 2.0, "c": 1.0}}
    reranked = {"q": {"c": 3.0, "a": 2.0, "b": 1.0}}
    assert list(fuse(first, reranked, 0.0)["q"]) == ["a", "b", "c"]
    assert list(fuse(first, reranked, 1.0)["q"]) == ["c", "a", "b"]


def test_fuse_prefers_documents_both_runs_rank_high():
    first = {"q": {f"d{i}": float(10 - i) for i in range(10)}}  # d0 first
    reranked = {"q": {"d9": 10.0, "d1": 9.0, **{f"d{i}": float(8 - i) for i in range(2, 9)}, "d0": -1.0}}
    order = list(fuse(first, reranked, 0.5)["q"])
    assert order[0] == "d1"  # 2nd in both runs beats d0 (1st, then last) and d9 (last, then 1st)
    assert set(order) == set(first["q"])
    scores = list(fuse(first, reranked, 0.5)["q"].values())
    assert all(a > b for a, b in zip(scores, scores[1:]))


def test_fuse_ties_keep_the_first_stage_order():
    first = {"q": {"a": 2.0, "b": 1.0}}
    reranked = {"q": {"b": 2.0, "a": 1.0}}  # mirror image: equal fused scores at weight 0.5
    assert list(fuse(first, reranked, 0.5)["q"]) == ["a", "b"]

def test_model_names():
    assert resolve("bgebase") == "BAAI/bge-reranker-base"
    assert resolve("reteco-team/reranker-ft") == "reteco-team/reranker-ft"
    assert short_name("BAAI/bge-reranker-base") == "bgebase"
    assert short_name("reteco-team/reranker-ft") == "reranker-ft"


@pytest.mark.parametrize("seed", [0, 1])
def test_subset_is_balanced_by_depth_and_reproducible(seed):
    turns = [{"domain": d, "qid": f"c{c}_turn_{n}"} for d in ("biology", "law") for c in range(50) for n in range(1, 7)]
    picked = sample_subset(turns, per_bucket=10, seed=seed)
    assert picked == sample_subset(turns, per_bucket=10, seed=seed)
    depths = [min(int(q.rsplit("_", 1)[1]), 5) for _, q in picked]
    assert all(depths.count(n) == 10 for n in range(1, 6))
    assert len(set(picked)) == len(picked)
