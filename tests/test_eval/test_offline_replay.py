"""快照、配置校验及离线引擎交叉验证。仅用虚构输入。"""

import os
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest

from mediZJ.eval import collector, runner
from mediZJ.eval.archive import load_snapshot, read_json, save_snapshot, write_private
from mediZJ.eval.config import CORE_METRICS, metric_status
from mediZJ.eval.datasets import fingerprint


@pytest.mark.parametrize("name", CORE_METRICS)
@pytest.mark.parametrize("score,met", [(0.89999, False), (0.9, True), (0.92, True)])
def test_targets_use_unrounded_scores_independently_of_execution(name, score, met):
    for errors in (0, 1):
        status = metric_status(name, score, errors, mode_accuracy=score)
        assert status["threshold"] == 0.90
        assert status["target_met"] is met
        assert status["pass"] is (met and not errors)
        if name == "routing":
            assert status["mode_pass"] is status["agent_pass"] is met


def example(tmp_path):
    cases = {
        "routing": [
            {
                "id": "r",
                "expected_mode": "single_agent",
                "expected_agents": ["a"],
                "question": "测试路由",
            }
        ],
        "retrieval": [{"id": "k", "query": "测试检索", "expected_doc_ids": ["A", "B"]}],
        "multiturn": [
            {
                "id": "m",
                "turns": [
                    {"content": "记录甲"},
                    {"content": "是哪一个？", "annotation": "指代甲"},
                ],
            }
        ],
    }
    votes = [{"mode": "single_agent", "agents": [a], "source": "llm"} for a in "abb"]
    hit = {"id": "c", "doc_id": "A", "relevance": 0.8}
    predictions = {
        "routing": {"r": votes},
        "retrieval": {
            "k": {
                "ranked": ["A"],
                "channels": {
                    "dense": [hit],
                    "bm25": [hit],
                    "entity": {},
                    "min_relevance": 0.65,
                },
            }
        },
        "multiturn": {
            "m": [
                {"answer": "PRIVATE_SYNTHETIC"},
                {
                    "answer": "PRIVATE_RESPONSE",
                    "judge": {
                        "met": [True],
                        "consistent": True,
                        "relevant": True,
                        "error": "none",
                    },
                },
            ]
        },
    }
    for name, rows in cases.items():
        write_private(tmp_path / f"{name}_cases.json", rows)
    source = tmp_path / "predictions.json"
    settings = {
        "metrics": list(cases),
        "runs": 3,
        "top_k": 5,
        "limit": None,
        "audit_percent": 20,
    }
    save_snapshot(source, settings, cases, predictions)
    return source


def test_fingerprint_rejects_tamper_missing_ids_changed_dataset_and_links(tmp_path):
    src = example(tmp_path)
    data, cases = load_snapshot(src, tmp_path)
    assert data["dataset_hashes"]["routing"] == fingerprint(cases["routing"])
    if os.name == "posix":
        assert src.stat().st_mode & 0o777 == 0o600
    link = tmp_path / "via-link"
    link.symlink_to(src)
    with pytest.raises(ValueError):
        load_snapshot(link, tmp_path)
    data["settings"]["runs"] = 4
    write_private(src, data)
    with pytest.raises(ValueError, match="校验"):
        load_snapshot(src, tmp_path)
    src = example(tmp_path)
    snap = read_json(src)
    save_snapshot(src, {**snap["settings"], "runs": 0}, cases, snap["predictions"])
    with pytest.raises(ValueError, match="配置"):
        load_snapshot(src, tmp_path)
    save_snapshot(src, snap["settings"], cases, {**snap["predictions"], "routing": {}})
    with pytest.raises(ValueError, match="ID"):
        load_snapshot(src, tmp_path)
    src = example(tmp_path)
    write_private(
        tmp_path / "routing_cases.json", [{**cases["routing"][0], "question": "修改"}]
    )
    with pytest.raises(ValueError, match="不一致"):
        load_snapshot(src, tmp_path)
    write_private(src, [])
    with pytest.raises(ValueError):
        read_json(src)
    write_private(src, {"a": 1})
    with pytest.raises(ValueError):
        write_private(src, {"b": float("nan")})
    assert read_json(src) == {"a": 1}


@pytest.mark.parametrize(
    "args",
    [
        ["--mode", "replay"],
        ["--mode", "collect", "--predictions", "a"],
        ["--predictions", "a", "--top-k", "4"],
        ["--limit", "0"],
        ["--weights", "nan,0,0"],
        ["--metrics", "routing,routing"],
        ["--runs", "0"],
        ["--concurrency", "7"],
        ["--score-abtest", "--metrics", "retrieval"],
        ["--metrics", "unknown"],
    ],
)
def test_invalid_options_rejected_before_collection(args):
    with pytest.raises(SystemExit):
        runner._parse(args)


def test_runtime_checks_and_model_environment_are_separate(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "RUNTIME", tmp_path)
    with pytest.raises(FileNotFoundError):
        runner.scoring_command()
    (tmp_path / "vendor").mkdir()
    (tmp_path / "score.py").touch()
    assert "-S" in runner.scoring_command()
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    monkeypatch.setenv("MEDIZJ_PASSWORD_HASHES", "private")
    monkeypatch.setenv("OTHER_SECRET", "private")
    for inference in (False, True):
        env = runner._child_env(inference=inference)
        assert (
            "MEM0_API_KEY" not in env
            and "MEDIZJ_PASSWORD_HASHES" not in env
            and "OTHER_SECRET" not in env
        )
        assert ("LLM_API_KEY" in env) == inference
        assert env["PYTHON_DOTENV_DISABLED"] == "1"
    monkeypatch.delenv("LLM_API_KEY")
    with pytest.raises(ValueError, match="密钥"):
        runner._core(runner._parse([]), ["routing"], tmp_path)


@pytest.mark.skipif(
    not (runner.RUNTIME / ".venv/bin/python").exists(),
    reason="需要同步 eval_runtime 独立评分依赖",
)
def test_inspect_and_ir_measures_replay_without_model_or_raw_answer(
    tmp_path, monkeypatch
):
    src = example(tmp_path)
    monkeypatch.delenv("LLM_API_KEY")
    monkeypatch.setattr(
        runner,
        "_child_env",
        lambda *, inference: {} if not inference else pytest.fail("禁止采集"),
    )
    path = tmp_path / "saved"
    assert (
        runner.main(
            [
                "--predictions",
                str(src),
                "--dataset-dir",
                str(tmp_path),
                "--job-dir",
                str(path),
                "--strict",
            ]
        )
        == 1
    )
    report = read_json(path / "report.json")
    assert (
        report["mode"] == "replay" and report["complete"] and not report["targets_met"]
    )
    assert report["engine"]["inspect_ai"] and report["engine"]["ir_measures"]
    r = report["results"]
    assert r["routing"]["inspect"]["exact"] == 0 and r["multiturn"]["score"] == 1
    assert r["retrieval"]["score"] == 0.5 and r["retrieval"]["avg_precision"] == 0.2
    assert r["retrieval"]["avg_ndcg"] == pytest.approx(1 / (1 + 1 / 1.5849625007))
    assert len(list((path / "inspect").glob("*.eval"))) == 3
    for ext in ("md", "json"):
        text = (path / f"report.{ext}").read_text()
        assert "PRIVATE_" not in text and "测试路由" not in text
    assert read_json(path / "progress.json") == {"stage": "complete"}
    with pytest.raises(FileExistsError):
        runner.main(["--job-dir", str(path)])


async def test_collector_checkpoints_and_uses_fixed_inputs(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from mediZJ.eval import helpers
    from mediZJ.eval.evaluators import retrieval_eval, routing_eval, multiturn_eval
    from mediZJ.core import llm_client

    src = example(tmp_path)
    snapshot, cases = load_snapshot(src, tmp_path)
    client = Mock(model_name="model", reasoning_effort="high", temperature=0.4)
    client.with_reasoning_effort.return_value = client
    monkeypatch.setattr(llm_client, "LLMClient", Mock(return_value=client))
    coord = Mock()
    monkeypatch.setattr(
        helpers, "isolated_coordinator", lambda *a, **k: nullcontext(coord)
    )
    fake = Mock()

    def factory():
        return nullcontext((fake, {"doc_ids": ["A", "B"], "documents": 2, "chunks": 2}))

    monkeypatch.setattr(helpers, "temporary_knowledge_base", factory)

    def retrieval(samples, kb, **kwargs):
        assert kb is fake
        kwargs["progress"](1, 1)
        return snapshot["predictions"]["retrieval"]

    monkeypatch.setattr(retrieval_eval, "collect_retrieval", retrieval)
    monkeypatch.setattr(
        routing_eval,
        "collect_routing",
        AsyncMock(return_value=snapshot["predictions"]["routing"]),
    )
    monkeypatch.setattr(
        multiturn_eval,
        "collect_multiturn",
        AsyncMock(return_value=snapshot["predictions"]["multiturn"]),
    )
    settings = {
        **snapshot["settings"],
        "timeout": 10,
        "concurrency": 1,
        "effort": "high",
    }
    await collector.collect(tmp_path, settings, tmp_path)
    saved, loaded = load_snapshot(src, tmp_path)
    assert loaded == cases and saved["settings"]["model"] == "model"
    assert saved["predictions"] == snapshot["predictions"]
    monkeypatch.setattr(
        helpers,
        "temporary_knowledge_base",
        lambda: nullcontext((fake, {"doc_ids": []})),
    )
    with pytest.raises(ValueError, match="标注文档"):
        await collector.collect(tmp_path, settings, tmp_path)
    assert read_json(src)["settings"]["metrics"] == ["routing"]
    assert not any(path.name.endswith(".db") for path in tmp_path.iterdir())


def test_temporary_kb_cannot_reuse_live_instance(tmp_path, monkeypatch):
    from mediZJ.knowledge.milvus_kb import MedicalKnowledgeBase
    from mediZJ.eval.helpers import temporary_knowledge_base

    monkeypatch.setattr(MedicalKnowledgeBase, "_instance", object())
    with pytest.raises(RuntimeError, match="独立评测"):
        with temporary_knowledge_base(tmp_path):
            pytest.fail()
    monkeypatch.setattr(MedicalKnowledgeBase, "_instance", None)
    with pytest.raises(ValueError, match="为空"):
        with temporary_knowledge_base(tmp_path):
            pytest.fail()
    (tmp_path / "01_lifestyle_demo.txt").write_text("只读测试", encoding="utf-8")
    fake = Mock()

    def init(self, db_path):
        self.db_path = db_path
        self.milvus_client = fake
        self.add_documents = lambda docs: len(docs)

    monkeypatch.setattr(MedicalKnowledgeBase, "__init__", init)
    with temporary_knowledge_base(tmp_path) as (kb, meta):
        assert meta["documents"] == 1 and Path(kb.db_path).parent.is_dir()
    assert not Path(kb.db_path).parent.exists()
    fake.close.assert_called_once()
    assert MedicalKnowledgeBase._instance is None


def test_conversation_resampling_preserves_clusters_and_avoids_false_precision():
    from mediZJ.eval.report import _interval

    yes, no = (
        {"passed_checks": 2, "total_checks": 2},
        {"passed_checks": 0, "total_checks": 1},
    )
    assert _interval("multiturn", [yes]) is None
    assert _interval("multiturn", [yes, yes]) is None
    rows = [yes, no] * 5
    bounds = _interval("multiturn", rows)
    assert bounds == _interval("multiturn", rows)
    assert bounds and 0 < bounds[0] < 2 / 3 < bounds[1] < 1
    # 对话内的两个通过轮次不能被拆成独立的观测。
    possible = {2 * i / (10 + i) for i in range(11)}
    assert set(bounds).issubset(possible)
