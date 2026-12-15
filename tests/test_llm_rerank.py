from semeval_reteco.llm_rerank import no_ids, parse_order


def test_parse_order():
    # duplicates and unknown ids dropped, forgotten passages last, the <think> part ignored
    assert parse_order("<think>[9] > [1]</think> <answer> [3] > [1] > [3] > [7] </answer>", 4) == ([2, 0, 1, 3], True)
    # cut off before the answer, or an answer without ids: the old order stays
    assert parse_order("<think> I was cut off at [4]", 3) == ([0, 1, 2], False)
    assert parse_order("<think>x</think><answer>none</answer>", 2) == ([0, 1], False)


def test_no_ids():
    assert no_ids("see [12] and [a]") == "see (12) and [a]"
