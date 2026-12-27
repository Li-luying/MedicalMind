"""题集保存不调用 LLM，上传的内容只作为输入和评测标注。"""

import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from mediZJ.api.services.evaluation_datasets import (
    DatasetError,
    get_dataset,
    list_datasets,
    normalize,
    save_dataset,
)
from mediZJ.api.services.evaluation_import import parse_upload

ROUTE = {"question": "什么是血压？", "expected_agents": ["consultation_agent"]}


@pytest.mark.parametrize(
    "rows",
    [
        [],
        "bad",
        {"routing": None},
        {"bad": []},
        [None],
        [{"id": "abc"}],
        {"retrieval": ["bad"]},
        [{"query": "问题", "expected_doc_ids": ["bad"]}],
        [ROUTE] * 2,
        [ROUTE] * 501,
        [{**ROUTE, "id": "../../other"}],
        [{**ROUTE, "role": "admin"}],
        [{**ROUTE, "question": " "}],
        [{**ROUTE, "expected_agents": ["unknown"]}],
        [{**ROUTE, "expected_agents": ["diagnostic_agent"] * 2}],
        [{**ROUTE, "expected_mode": "swarm"}],
        [
            {
                **ROUTE,
                "context": {"recent_history": [{"role": "system", "content": "x"}]},
            }
        ],
        [{"turns": [{"content": "q"}]}],
        [
            {
                "turns": [
                    {"content": "q", "annotation": "a"},
                    {"content": "t", "annotation": "b"},
                ]
            }
        ],
        [{"turns": [{"content": "q"}, {"content": "t"}]}],
        [
            {
                "turns": [
                    {"content": "q"},
                    {"content": "t", "annotation": "b", "expect_refers_to": "turn_2"},
                ]
            }
        ],
        [
            {
                "turns": [
                    {"content": "q"},
                    {"content": "t", "annotation": "b", "require_judge": "false"},
                ]
            }
        ],
        [
            {
                "turns": [{"content": "q"}, {"content": "t", "annotation": "b"}],
                "dimension": "<img>",
            }
        ],
    ],
)
def test_bad_inputs_rejected(rows):
    with pytest.raises(DatasetError):
        normalize(rows)


@pytest.mark.parametrize(
    "format,body",
    [
        ("csv", b"metric,id,question\nunknown,one,question"),
        ("csv", b"metric,id,question\nrouting,r1,q"),
        ("csv", b"metric,id,question\nrouting,r1"),
        ("csv", b"metric,id,question,id\nrouting,r1,q,id"),
        ("csv", b"metric,id,question,turn\nmultiturn,m1,t,2"),
        ("csv", b"metric,id,question,turn,require_judge\nmultiturn,m1,t,1,ture"),
        ("csv", b'metric,id,question\nrouting,"bad'),
        ("csv", b"\x00"),
        ("json", b"\xff"),
        ("json", b"{"),
        ("json", b'{"routing": [],"routing": []}'),
        ("json", b'[{"question":NaN}]'),
        ("json", b'[{"query":Infinity}]'),
    ],
)
def test_bad_upload_message_is_safe(format, body):
    with pytest.raises(DatasetError):
        parse_upload(body, format)


def test_csv_handles_bom_quotes_and_grouped_turns():
    body = '\ufeffmetric,id,question,turn,context_checks,expected_agents\nrouting,r,"带逗号,和引号""",,,diagnostic_agent|research_agent\nmultiturn,m,甲,1,,\nmultiturn,m,乙,2,关联前文|保持主体,\n'
    rows = parse_upload(body.encode(), "csv")
    assert rows["routing"][0]["expected_mode"] == "swarm"
    assert rows["routing"][0]["question"] == '带逗号,和引号"'
    assert rows["multiturn"][0]["turns"][1]["context_checks"] == [
        "关联前文",
        "保持主体",
    ]
    assert (
        parse_upload(json.dumps({"name": "样本", "cases": rows}).encode(), "json")
        == rows
    )
    assert normalize([ROUTE])["routing"][0]["id"].startswith("routing_")


def test_simultaneous_saves_preserve_both_versions_and_skip_incomplete_entries(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("MEDIZJ_EVAL_DIR", str(tmp_path))

    def save(i):
        return save_dataset("同名", [{**ROUTE, "question": f"问题 {i}"}])

    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(save, range(5)))
    assert len({d["id"] for d in results}) == 5
    for i, summary in enumerate(results):
        assert (
            get_dataset(summary["id"])["cases"]["routing"][0]["question"] == f"问题 {i}"
        )
    d = tmp_path / ".datasets"
    link = d / "ds-20261231T123456Z-001122334455"
    link.symlink_to(d / results[0]["id"], target_is_directory=True)
    (d / "ds-20261010T000000Z-abcdefabcdef").mkdir()
    assert len(list_datasets()) == 6
    with pytest.raises(FileNotFoundError):
        get_dataset(link.name)
    (d / results[0]["id"] / "meta.json").write_text("corrupt")
    assert len(list_datasets()) == 5
