"""临床指南的返回数量、编号和发给模型的副本。"""

from unittest.mock import Mock

import pytest

from mediZJ.core.skill_loader import load_skill_function
from mediZJ.lgraph.tool_executor import _model_tool_result
from mediZJ.lgraph.worker import create_worker


@pytest.fixture
def guideline(monkeypatch):
    lookup = load_skill_function(
        "clinical-guideline", "guideline", "clinical_guideline"
    )
    kb = Mock()
    monkeypatch.setitem(lookup.__globals__, "_kb_instance", kb)
    return lookup, kb.search


def doc(key):
    return {
        "content": f"第{key}篇资料的正文",
        "metadata": {
            "doc_id": key,
            "disease": f"主题{key}",
            "organization": f"机构{key}",
            "year": 2000,
            "filename": f"{key}.txt",
        },
        "relevance": 0.7,
        "score": 0.01,
    }


@pytest.mark.parametrize(("limit", "count"), [(1, 1), (3, 3), (9, 5)])
async def test_each_citable_result_has_one_number_and_one_model_copy(
    guideline, limit, count
):
    lookup, search = guideline
    search.return_value = [
        doc(""),
        doc("a"),
        doc("a"),
        {**doc("b"), "content": " "},
        *(doc(k) for k in "bcdef"),
    ]
    result = await lookup("综合问题", max_results=limit)
    search.assert_called_once_with(
        query="综合问题 临床指南 诊疗规范",
        top_k=count,
        filter_type="clinical_guideline",
    )
    assert result["organization"] == "机构a"
    assert len(result["references"]) == count
    message = _model_tool_result("clinical_guideline", result)
    for i, source in enumerate(result["references"], 1):
        assert source["index"] == i and source["score"] == 0.7
        assert f"引用编号: [{i}]" in message["answer"]
        assert message["answer"].count(source["content"]) == 1
        metadata = message["references"][i - 1]
        assert metadata["organization"] == source["organization"]
        assert "content" not in metadata and "snippet" not in metadata


async def test_empty_and_untraceable_guidelines_never_look_cited(guideline):
    lookup, search = guideline
    search.return_value = [doc("")]
    result = await lookup("测试")
    assert search.call_args.kwargs["top_k"] == 1
    assert not result["references"] and "未找到" in result["answer"]
    assert _model_tool_result("clinical_guideline", result) == result


@pytest.mark.parametrize("limit", [True, 0, -1, 2.5, "3"])
async def test_bad_limit_rejected_before_query(guideline, limit):
    lookup, search = guideline
    with pytest.raises(ValueError):
        await lookup("测试", limit)
    search.assert_not_called()


@pytest.mark.parametrize(
    "role", ["consultation_agent", "research_agent", "diagnostic_agent"]
)
def test_prompt_matches_supervisor_business_tool_budget(role):
    prompt = create_worker(role, Mock()).get_base_system_prompt_stable()
    assert "最多执行一次业务工具" in prompt
