"""局部引用不能沿用同号的全局来源，且终版文本须可安全重复校验。"""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from mediZJ.lgraph.supervisor_graph import _apply_renumber_to_contributions
from mediZJ.swarm.citations import renumber_citations
from mediZJ.swarm.swarm_coordinator import (
    filter_used_citations,
    normalize_citations,
    used_citation_indexes,
)


def _sources(*docs):
    return [{"index": i, "doc_id": doc} for i, doc in enumerate(docs, 1)]


def test_per_subtask_mapping_does_not_borrow_unknown_global_numbers():
    sources = _sources("A", "B")
    original = deepcopy(sources)
    first = SimpleNamespace(result={"answer": "甲[1，2]，乙[3]。", "references": sources})
    second = SimpleNamespace(result={"answer": "丙[1]，丁[2]。", "references": _sources("C")})
    no_refs = SimpleNamespace(result={"answer": "无来源[1]。"})
    ctx = SimpleNamespace(agent_contributions={
        "worker": [first, second],
        "other": [no_refs, SimpleNamespace(result="not a dict")],
    })

    _apply_renumber_to_contributions(ctx, {"C": 1, "A": 2, "B": 3})

    assert first.result["answer"] == "甲[2,3]，乙。"
    assert second.result["answer"] == "丙[1]，丁。"
    assert no_refs.result["answer"] == "无来源。"
    assert sources == original


def test_ranges_are_expanded_before_non_monotone_remapping_and_deduplication():
    text = "证据[1-3， 1, 5, 4]。"
    refs = _sources("A", "B", "C", "D", "A")
    assert renumber_citations(text, refs, {"A": 4, "B": 1, "C": 3}) == "证据[4,1,3]。"
    assert renumber_citations("依据[1,2]", _sources("", None), {"": 2}) == "依据"


@pytest.mark.parametrize("bad", [
    "0", "0-3", "1-51", "99999999999999-100000000000060", "2-1", "1-3-6", "1-50,1",
    "1" * 5000, "1,,3",
])
def test_rejects_invalid_or_over_budget_markers_without_partial_expansion(bad):
    text = f"开头[{bad}]后文[2]。"
    assert normalize_citations(text, _sources("A", "B", "C")) == "开头后文[2]。"
    assert used_citation_indexes(text) == {2}


def test_maximum_range_output_can_be_read_again_without_omission():
    refs = _sources(*range(50))
    text = normalize_citations("证据[1–50]。", refs)
    assert used_citation_indexes(text) == set(range(1, 51))
    assert normalize_citations(text, refs) == text
    assert filter_used_citations(text, refs) == refs


def test_duplicate_indexes_cannot_overwrite_unrelated_sources():
    refs = [None, {}, {"index": True}, {"index": "3"}, *_sources("A", "B")]
    refs += _sources("C", "B")
    assert normalize_citations("结论[1,2,3]", refs) == "结论[2]"
    assert renumber_citations("结论[1,2,3]", refs, {"B": 4, "C": 1}) == "结论[4]"
    assert filter_used_citations("结论[1,2,3]", refs) == [{"index": 2, "doc_id": "B"}]


def test_prose_code_markdown_and_followups_are_not_sources():
    before = (
        "普通文字[说明]，转义\\[1]，行内 `x[2]`，\n"
        "```py\nx = [3,4]\n```\n"
        "~~~json\n[5]\n~~~\n"
        "[6](https://example.test) [网页][7] [8][网页] ![9](image.png)\n"
        "[标题[1]](https://example.test) https://example.test?q=[1]。\n"
        "[10]: https://example.test\n"
        "<!--followups: 问题[11]|下一步|如何继续-->"
    )
    text = before + "建议[12][13]。"
    assert used_citation_indexes(text) == {12, 13}
    assert normalize_citations(text, [{"index": 13}]) == before + "建议[13]。"
    assert filter_used_citations(before, _sources(*range(11))) == []


def test_sparse_numbers_and_web_metadata_unchanged():
    refs = [{"index": 8, "url": "https://example.test"}, {"index": 2, "doi": "doi"}]
    assert normalize_citations("建议[ 2， 8,2,15 ]。", refs) == "建议[2,8]。"
    assert filter_used_citations("建议[2,8]。", refs) == refs
    assert normalize_citations("没有引用", refs) == "没有引用"
    assert normalize_citations("没有来源[2]。", []) == "没有来源。"
