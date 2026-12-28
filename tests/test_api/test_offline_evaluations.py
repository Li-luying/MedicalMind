"""只在临时目录启动受控假任务。真实评分器在 test_offline_replay 覆盖。"""

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi.testclient import TestClient

from mediZJ.api import auth
from mediZJ.api.main import app
from mediZJ.api.services import evaluation_jobs as jobs
from mediZJ.eval.archive import new_id, read_json, write_private
from mediZJ.eval.evaluators.multiturn_eval import score_multiturn
from mediZJ.eval.helpers import DOCUMENTS
from mediZJ.eval.report import finish
from mediZJ.memory.session_db import SessionDB
from tests.test_api.auth_helpers import login_payload


URL = "/api/evaluations"
HEADER = {"X-MedicalMind-Evaluation": "1"}


@pytest.fixture(autouse=True)
def folder(tmp_path, monkeypatch):
    root = tmp_path / "private"
    monkeypatch.setenv("MEDIZJ_EVAL_DIR", str(root))
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    monkeypatch.setattr(jobs, "scoring_command", Mock(return_value=["offline"]))
    monkeypatch.setattr(
        jobs.asyncio,
        "create_subprocess_exec",
        AsyncMock(side_effect=AssertionError("禁止启动真实模型任务")),
    )
    return root


@pytest.fixture
def client(tmp_path, monkeypatch):
    SessionDB.reset()
    service = auth.AuthService(SessionDB(str(tmp_path / "test.db")))
    monkeypatch.setattr(auth, "_auth_service", service)
    with TestClient(app, base_url="https://unit.test") as http:
        yield http
    SessionDB.reset()


def seed(root, *, state="completed", raw=True):
    path = root / new_id()
    path.mkdir(parents=True)
    row = {
        "run_id": path.name,
        "state": state,
        "kind": "full",
        "started_at": "2026-01-01T00:00:00Z",
    }
    write_private(path / "status.json", row)
    if state == "completed":
        write_private(
            path / "report.json",
            {
                "run_id": path.name,
                "complete": True,
                "results": {"routing": {"score": 0.75}},
            },
        )
        write_private(path / "report.md", "# report")
    if raw:
        write_private(path / "predictions.json", {"private": "PRIVATE_INPUT"})
    return path


def login(client, role):
    assert client.post("/api/auth/login", json=login_payload(role)).status_code == 200


def test_no_public_or_member_access(client, folder):
    p = seed(folder)
    for code in (401, 403):
        if code == 403:
            login(client, "bob")
        for url in [URL, f"{URL}/{p.name}", f"{URL}/{p.name}/download"]:
            assert client.get(url).status_code == code
        for url in (URL, f"{URL}/{p.name}/cancel"):
            assert (
                client.post(url, headers=HEADER, json={"kind": "quick"}).status_code
                == code
            )
    assert not (folder / ".evaluation.lock").exists()


def test_admin_report_and_download_never_expose_raw_input(client, folder):
    login(client, "admin")
    p = seed(folder)
    overview = client.get(URL)
    assert (
        overview.status_code == 200 and "no-store" in overview.headers["cache-control"]
    )
    data = overview.json()
    assert data["items"][0]["scores"] == {"routing": 0.75}
    assert data["items"][0]["replayable"] and not data["busy"]
    assert data["counts"] == {"routing": 100, "retrieval": 100, "multiturn": 50}
    for suffix in ("", "/download", "/download?format=json"):
        result = client.get(f"{URL}/{p.name}" + suffix)
        assert result.status_code == 200 and "PRIVATE_INPUT" not in result.text
        assert "no-store" in result.headers["cache-control"]
        if suffix:
            assert result.headers["content-disposition"].startswith("attachment;")
    assert client.get(f"{URL}/{p.name}/download?format=predictions").status_code == 422
    assert client.get(f"{URL}/{p.name}/predictions.json").status_code == 404
    assert client.get(f"{URL}/.current.json").status_code == 404
    (p / "report.md").unlink()
    (p / "report.md").symlink_to(p / "predictions.json")
    assert client.get(f"{URL}/{p.name}/download").status_code == 404
    other = folder / new_id()
    other.symlink_to(p)
    assert client.get(f"{URL}/{other.name}").status_code == 404


def test_score_target_and_execution_are_separate_in_history_and_exports(client, folder):
    login(client, "admin")
    path = seed(folder, state="partial")
    cases = [
        {
            "id": f"mt_{i}",
            "turns": [
                {"content": "约在明天下午。"},
                {"content": "约在哪天？", "expect_context_keywords": ["明天"]},
            ],
        }
        for i in range(10)
    ]
    predictions = {
        case["id"]: [{"answer": "好的"}, {"answer": "您说的是明天下午安排的预约。"}]
        for case in cases
    }
    predictions["mt_9"][1] = {"error": "RuntimeError"}
    result = score_multiturn(cases, predictions, audit_percent=0)
    report = finish(
        path,
        {"settings": {}, "sha256": "frozen", "dataset_hashes": {}},
        {
            "results": {"multiturn": result},
            "engine": {"inspect_ai": "test", "ir_measures": "test"},
        },
        "collect",
        None,
    )
    assert report["targets_met"] and not report["complete"]
    assert result["target_met"] and not result["pass"]
    # 模拟历史存档，界面和两种下载都应使用新目标，且不改写原件。
    result.pop("target_met")
    result["threshold"] = 0.935
    report["targets_met"] = False
    write_private(path / "report.json", report)
    write_private(path / "report.md", "旧报告")
    original = (path / "report.json").read_bytes()
    url = f"{URL}/{path.name}"
    current = client.get(url).json()
    assert current == client.get(url + "/download?format=json").json()
    assert current["targets_met"] and not current["complete"]
    m = current["results"]["multiturn"]
    assert m["score"] == m["threshold"] == 0.9 and m["target_met"]
    assert m["details"] == result["details"] and m["errors"] == 1
    md = client.get(url + "/download").text
    assert "≥90.0% | 是 | 1 次" in md and "mt_9 | 2 | 生成失败" in md
    assert (path / "report.json").read_bytes() == original
    assert (path / "report.md").read_text() == "旧报告"


def test_admin_job_request_allowlist_origin_and_errors(client, folder, monkeypatch):
    login(client, "admin")
    assert client.post(URL, json={"kind": "full"}).status_code == 403
    for data in (
        {"kind": "custom"},
        {"kind": "full", "path": "/tmp/"},
        {"kind": "quick", "source_id": "other"},
        {"kind": "replay"},
    ):
        assert client.post(URL, json=data, headers=HEADER).status_code == 422
    for source in ("../other", new_id(), seed(folder, raw=False).name):
        assert (
            client.post(
                URL, json={"kind": "replay", "source_id": source}, headers=HEADER
            ).status_code
            == 404
        )
    assert client.post(f"{URL}/missing/cancel", headers=HEADER).status_code == 409
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    assert client.post(URL, json={"kind": "quick"}, headers=HEADER).status_code == 503
    with jobs._lock():
        assert (
            client.post(URL, json={"kind": "full"}, headers=HEADER).status_code == 409
        )
    runner = AsyncMock(return_value={"run_id": "test", "state": "running"})
    monkeypatch.setattr(jobs.jobs, "start", runner)
    assert client.post(URL, json={"kind": "full"}, headers=HEADER).status_code == 202
    runner.assert_awaited_once_with("full", None, None)
    monkeypatch.setattr(jobs.jobs, "cancel", AsyncMock())
    assert client.post(f"{URL}/test/cancel", headers=HEADER).json() == {
        "state": "cancelled"
    }


def test_stale_job_recovery_only_when_lock_available(folder):
    p = seed(folder, state="running")
    write_private(folder / ".current.json", {"run_id": p.name})
    write_private(p / "progress.json", {"stage": "retrieval", "current": 1, "size": 30})
    with jobs._lock():
        data = jobs.list_jobs()
        assert data["busy"] and data["active"]["progress"]["current"] == 1
        with pytest.raises(FileNotFoundError):
            jobs.get_report(p.name)
    data = jobs.list_jobs()
    assert not data["busy"] and data["items"][0]["state"] == "failed"
    assert (
        data["items"][0]["failed_stage"] == "retrieval"
        and not (folder / ".current.json").exists()
    )
    write_private(p / "status.json", {"run_id": "mismatch"})
    assert jobs.list_jobs()["items"] == []


class FakeProcess:
    pid = 999999

    def __init__(self):
        self.returncode = None
        self.exit = asyncio.Event()

    def complete(self, code):
        self.returncode = code
        self.exit.set()

    async def wait(self):
        await self.exit.wait()
        return self.returncode


async def test_cross_worker_exclusion_cancellation_progress_and_no_key_for_replay(
    folder, monkeypatch
):
    p = seed(folder)
    svc = jobs.EvaluationJobs()
    proc = FakeProcess()
    spawn = AsyncMock(return_value=proc)
    monkeypatch.setattr(jobs.asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr(jobs.os, "killpg", lambda pid, sig: proc.complete(-sig))
    row = await svc.start("quick")
    assert ("--limit", "1") == spawn.call_args.args[-2:]
    assert "MEM0_API_KEY" not in spawn.call_args.kwargs["env"]
    assert (
        spawn.call_args.kwargs["start_new_session"]
        and spawn.call_args.kwargs["pass_fds"]
    )
    assert jobs.list_jobs()["active"]["run_id"] == row["run_id"]
    with pytest.raises(jobs.BusyError):
        await jobs.EvaluationJobs().start("full")
    with pytest.raises(FileNotFoundError):
        await svc.cancel("different")
    await svc.cancel(row["run_id"])
    assert read_json(folder / row["run_id"] / "status.json")["state"] == "cancelled"
    proc = FakeProcess()
    spawn.return_value = proc
    row = await svc.start("replay", p.name)
    assert "LLM_API_KEY" not in spawn.call_args.kwargs["env"]
    assert Path(spawn.call_args.args[-1]) == p / "predictions.json"
    path = folder / row["run_id"]
    write_private(path / "report.md", "ok")
    write_private(
        path / "report.json",
        {"run_id": path.name, "complete": False, "results": {"routing": {"score": 1}}},
    )
    monitor = svc._monitor
    proc.complete(2)
    await monitor
    assert read_json(path / "status.json")["state"] == "partial"
    assert jobs.get_report(row["run_id"])["results"]["routing"]["score"] == 1
    assert not jobs.list_jobs()["busy"]
    proc = FakeProcess()
    spawn.return_value = proc
    await svc.start("full")
    await svc.stop()
    assert not jobs.list_jobs()["busy"]


async def test_failed_launch_is_recorded_without_exception_body(folder, monkeypatch):
    monkeypatch.setattr(
        jobs.asyncio,
        "create_subprocess_exec",
        AsyncMock(side_effect=OSError("private key detail")),
    )
    svc = jobs.EvaluationJobs()
    with pytest.raises(OSError):
        await svc.start("full")
    result = jobs.list_jobs()
    assert result["items"][0]["failed_stage"] == "setup" and "private key" not in str(
        result
    )
    assert not result["busy"] and not (folder / ".current.json").exists()


def test_library_routes_require_admin_and_write_guard(client, folder):
    prefix = URL + "/datasets"
    for code in (401, 403):
        if code == 403:
            login(client, "bob")
        for url in ("/resources", "/builtin", "/template/json", "/template/csv"):
            assert client.get(prefix + url).status_code == code
        for url in ("", "/parse?format=json"):
            assert (
                client.post(prefix + url, headers=HEADER, json=[]).status_code == code
            )
    assert not (folder / ".datasets").exists()
    login(client, "admin")
    assert client.post(prefix, json={}).status_code == 403
    assert client.post(prefix + "/parse?format=csv", content="").status_code == 403
    assert client.get(prefix + "/not-an-id").status_code == 404
    assert (
        client.post(
            URL, json={"kind": "full", "dataset_id": "../bad"}, headers=HEADER
        ).status_code
        == 404
    )
    assert (
        client.post(
            URL,
            json={
                "kind": "replay",
                "source_id": seed(folder).name,
                "dataset_id": "builtin",
            },
            headers=HEADER,
        ).status_code
        == 422
    )


def test_templates_roundtrip_versioned_custom_and_builtin_are_isolated(client, folder):
    login(client, "admin")
    prefix = URL + "/datasets"
    resources = client.get(prefix + "/resources").json()
    docs = resources["documents"]
    ids = {d["id"] for d in docs}
    assert len(ids) == len(docs) == len(list(DOCUMENTS.glob("*.txt")))
    assert all(set(d) == {"id", "title"} and d["title"] for d in docs)
    assert {
        "lifestyle_05_symptoms_emergency",
        "lifestyle_52_medication_布洛芬",
        "lifestyle_53_medication_对乙酰氨基酚",
    } <= ids
    original = client.get(prefix + "/builtin").json()
    assert original["turns"] == 164 and original["checks"] == 114
    assert (
        client.post(
            prefix + "/parse?format=json", headers=HEADER, json=original["cases"]
        ).json()
        == original["cases"]
    )
    for kind in ("csv", "json"):
        response = client.get(prefix + "/template/" + kind)
        assert (
            response.status_code == 200
            and "no-store" in response.headers["cache-control"]
        )
        data = client.post(
            prefix + "/parse?format=" + kind, headers=HEADER, content=response.content
        )
        assert data.status_code == 200
        cases = data.json()
        assert [len(cases[k]) for k in ("routing", "retrieval", "multiturn")] == [
            1,
            1,
            1,
        ]
        saved = client.post(
            prefix, headers=HEADER, json={"name": "手工样本", "cases": cases}
        )
        assert saved.status_code == 201
        meta = saved.json()
        path = folder / ".datasets" / meta["id"]
        assert path.stat().st_mode & 0o777 == 0o700
        assert (path / "cases.json").stat().st_mode & 0o777 == 0o600
        assert client.get(prefix + "/" + meta["id"]).json() == {**meta, "cases": cases}
        assert client.get(prefix + "/builtin").json() == original
    overview = client.get(URL).json()
    assert len(overview["datasets"]) == 3
    assert "cases" not in str(overview["datasets"])
    assert overview["datasets"][0]["id"] == "builtin"
    assert overview["items"] == []
    assert (
        client.post(
            prefix, headers=HEADER, json={"name": "<a>", "cases": cases}
        ).status_code
        == 422
    )
    assert (
        client.post(prefix, headers=HEADER, json={"file_path": "/tmp/x"}).status_code
        == 422
    )
    assert (
        client.post(
            prefix + "/parse?format=csv",
            headers=HEADER,
            content=b"a" * (resources["max_bytes"] + 1),
        ).status_code
        == 413
    )
    write_private(path / "cases.json", {"routing": cases["routing"]})
    assert client.get(prefix + "/" + meta["id"]).status_code == 404


async def test_retrieval_only_run_freezes_selected_cases_and_needs_no_model(
    folder, monkeypatch
):
    from mediZJ.api.services.evaluation_datasets import save_dataset, documents
    from mediZJ.eval.datasets import load_cases

    svc = jobs.EvaluationJobs()
    case = {"id": "doc1", "query": "甲", "expected_doc_ids": [documents()[0]["id"]]}
    ds = save_dataset("仅检索", {"retrieval": [case]})
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.setenv("LLM_BASE_URL", "unused")
    monkeypatch.setenv("BGE_ONNX_DIR", "/example/encoder")
    proc = FakeProcess()
    spawn = AsyncMock(return_value=proc)
    monkeypatch.setattr(jobs.asyncio, "create_subprocess_exec", spawn)
    row = await svc.start("full", dataset_id=ds["id"])
    path = folder / row["run_id"]
    args = spawn.call_args.args
    assert args[args.index("--metrics") + 1] == "retrieval"
    assert row["dataset_id"] == ds["id"] and row["dataset_sha256"] == ds["sha256"]
    assert Path(args[args.index("--dataset-dir") + 1]) == path / "dataset"
    assert "LLM_BASE_URL" not in spawn.call_args.kwargs["env"]
    assert spawn.call_args.kwargs["env"]["BGE_ONNX_DIR"] == "/example/encoder"
    newer = save_dataset("仅检索", {"retrieval": [{**case, "query": "乙"}]})
    assert newer["id"] != ds["id"] and newer["sha256"] != ds["sha256"]
    assert load_cases("retrieval", path / "dataset") == [case]
    assert not (path / "dataset/routing_cases.json").exists()
    write_private(path / "report.md", "ok")
    write_private(
        path / "report.json",
        {"run_id": path.name, "complete": True, "results": {"retrieval": {"score": 1}}},
    )
    write_private(path / "predictions.json", {})
    monitor = svc._monitor
    proc.complete(0)
    await monitor
    proc = FakeProcess()
    spawn.return_value = proc
    replay = await svc.start("replay", path.name)
    assert replay["dataset_id"] == ds["id"] and replay["dataset_name"] == "仅检索"
    assert spawn.call_args.args[-1] == str(path / "predictions.json")
    monitor = svc._monitor
    proc.complete(2)
    await monitor
