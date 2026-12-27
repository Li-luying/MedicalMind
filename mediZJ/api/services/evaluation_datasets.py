"""管理员私有题集。导入只解析数据，保存产生不可变的新版本，不启动推理。"""

import re
import unicodedata
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

from mediZJ.eval.archive import new_id, read_json, results_root, utc_now, write_private
from mediZJ.eval.config import CORE_METRICS
from mediZJ.eval.datasets import (
    Record,
    annotated,
    fingerprint,
    load_cases,
    validate_cases,
)
from mediZJ.eval.helpers import DOCUMENTS

MAX_BYTES = 1024 * 1024
MAX_CASES = 500
BUILTIN = "builtin"
DATASET_ID = re.compile(r"ds-[0-9]{8}T[0-9]{6}Z-[0-9a-f]{12}")
TITLE = re.compile(r"[\w .()（）·-]{1,60}")
Text = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)
]
Tag = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=160)
]
Code = Annotated[
    str, StringConstraints(strip_whitespace=True, pattern=r"^[\w][\w.-]{0,95}$")
]
Worker = Literal["consultation_agent", "diagnostic_agent", "research_agent"]


class DatasetError(ValueError):
    """可以安全向管理员展示的校验提示，不含题干、原文件或服务路径。"""


class _Fields(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class _History(_Fields):
    role: Literal["user", "assistant"]
    content: Text


class _Context(_Fields):
    recent_history: list[_History] = Field(default_factory=list, max_length=12)
    personal_profile: Text = ""
    collected_info: Text = ""
    clarify_rounds: int = Field(default=0, ge=0, le=10)


class _Route(_Fields):
    id: Code
    question: Text
    expected_agents: list[Worker] = Field(min_length=1, max_length=3)
    expected_mode: Literal["single_agent", "swarm"]
    context: _Context = Field(default_factory=_Context)
    difficulty: Tag = ""
    category: Tag = ""
    annotation_note: Text = ""


class _Retrieval(_Fields):
    id: Code
    query: Text
    expected_doc_ids: list[Code] = Field(min_length=1, max_length=30)
    expected_doc_types: list[Tag] = Field(default_factory=list, max_length=30)
    relevant_keywords: list[Tag] = Field(default_factory=list, max_length=30)


class _Turn(_Fields):
    role: Literal["user"] = "user"
    content: Text
    context_checks: list[Text] = Field(default_factory=list, max_length=12)
    expect_context_keywords: list[Tag] = Field(default_factory=list, max_length=20)
    expect_refers_to: Tag = ""
    annotation: Text = ""
    require_judge: bool = False


class _Conversation(_Fields):
    id: Code
    turns: list[_Turn] = Field(min_length=2, max_length=12)
    dimension: Annotated[
        str, StringConstraints(strip_whitespace=True, pattern=r"^[\w .()（）·-]{1,40}$")
    ] = "其他"
    description: Text = ""


_SCHEMAS: dict[str, type[BaseModel]] = {
    "routing": _Route,
    "retrieval": _Retrieval,
    "multiturn": _Conversation,
}
_LABELS = {"routing": "路由", "retrieval": "检索", "multiturn": "多轮"}


@lru_cache(maxsize=1)
def documents() -> list[dict[str, str]]:
    """只提供此评测用的语料目录，不访问线上用户文档。"""
    from mediZJ.knowledge.scripts.import_hardcoded_data import (
        load_documents_from_directory,
    )

    return [
        {"id": doc["id"], "title": doc["content"].strip().splitlines()[0][:96]}
        for doc in load_documents_from_directory(DOCUMENTS)
    ]


def _normalize_case(metric: str, entry: Any, position: int) -> Record:
    where = f"{_LABELS[metric]}第 {position} 条"
    if not isinstance(entry, dict):
        raise DatasetError(f"{where}应为对象")
    raw = entry.copy()
    if "id" not in raw:
        raw["id"] = f"{metric}_{fingerprint(entry)[:12]}"
    if metric == "routing" and isinstance(raw.get("expected_agents"), list):
        raw.setdefault(
            "expected_mode",
            "single_agent" if len(raw["expected_agents"]) == 1 else "swarm",
        )
    try:
        case = _SCHEMAS[metric].model_validate(raw).model_dump(exclude_unset=True)
    except ValidationError as exc:
        err = exc.errors(include_input=False, include_url=False)[0]
        loc = ".".join(
            str(k)
            if isinstance(k, int)
            else k
            if re.fullmatch(r"[a-z_]+", k)
            else "字段"
            for k in err["loc"]
        )
        raise DatasetError(f"{where}的 {loc} 缺失、格式不正确或超出限制") from None
    if metric == "routing":
        agents = case["expected_agents"]
        if len(set(agents)) != len(agents) or (case["expected_mode"] == "swarm") != (
            len(agents) > 1
        ):
            raise DatasetError(f"{where}的角色重复或与执行模式不符")
    elif metric == "retrieval":
        refs = case["expected_doc_ids"]
        if len(set(refs)) != len(refs) or set(refs) - {
            doc["id"] for doc in documents()
        }:
            raise DatasetError(
                f"{where}的目标文档重复或不在评测语料库中，请查阅文档目录"
            )
    else:
        for i, turn in enumerate(case["turns"]):
            if not i and (
                annotated(1, turn)
                or turn.get("expect_refers_to")
                or turn.get("require_judge")
            ):
                raise DatasetError(f"{where}首轮只提供背景，请把判据填在追问中")
            if i and not annotated(i, turn):
                raise DatasetError(f"{where}第 {i + 1} 轮缺少上下文判据或关键词")
    return case


def normalize(raw: Any) -> Record:
    if isinstance(raw, list):
        grouped: Record = {}
        for row in raw:
            fields = set(row) if isinstance(row, dict) else set()
            key = fields & {"question", "query", "turns"}
            if len(key) != 1:
                raise DatasetError(
                    "请通过 question、query 或 turns 唯一标明每道题的类型"
                )
            category = {
                "question": "routing",
                "query": "retrieval",
                "turns": "multiturn",
            }[key.pop()]
            grouped.setdefault(category, []).append(row)
        raw = grouped
    if not isinstance(raw, dict) or set(raw) - set(CORE_METRICS):
        raise DatasetError(
            "题集应为题目数组或包含 routing、retrieval、multiturn 的对象"
        )
    if any(not isinstance(rows, list) for rows in raw.values()):
        raise DatasetError("各类题目必须是数组")
    if not 1 <= sum(map(len, raw.values())) <= MAX_CASES:
        raise DatasetError(f"每个题集需包含 1 至 {MAX_CASES} 道题或对话")
    result: Record = {}
    for metric in CORE_METRICS:
        if not raw.get(metric):
            continue
        cases, seen = [], set()
        for i, row in enumerate(raw[metric], 1):
            entry = _normalize_case(metric, row, i)
            question = (
                entry.get("question")
                or entry.get("query")
                or [t["content"] for t in entry["turns"]]
            )
            signature = fingerprint(
                [
                    unicodedata.normalize("NFKC", str(question)).casefold().strip(),
                    entry.get("context", {}),
                ]
            )
            if signature in seen:
                raise DatasetError(f"{_LABELS[metric]}第 {i} 条题干和上下文重复")
            seen.add(signature)
            cases.append(entry)
        try:
            result[metric] = validate_cases(metric, cases)
        except ValueError as exc:
            raise DatasetError(str(exc)) from None
    return result


def _summary(dataset_id: str, name: str, cases: Record) -> Record:
    groups = cases.get("multiturn", [])
    return {
        "id": dataset_id,
        "name": name,
        "sha256": fingerprint(cases),
        "counts": {m: len(cases.get(m, [])) for m in CORE_METRICS},
        "turns": sum(len(c["turns"]) for c in groups),
        "checks": sum(
            annotated(i, t) for c in groups for i, t in enumerate(c["turns"])
        ),
    }


def _root() -> Path:
    root = results_root() / ".datasets"
    if root.is_symlink():
        raise OSError("无效的题集存储位置")
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    return root


def save_dataset(name: str, raw: Any) -> Record:
    if not isinstance(name, str) or not TITLE.fullmatch(name.strip()):
        raise DatasetError(
            "请输入 1 至 60 个字的题集名，可用文字、数字、空格、点、括号或短横线"
        )
    cases = normalize(raw)
    dataset_id = "ds-" + new_id()
    summary = {**_summary(dataset_id, name.strip(), cases), "created_at": utc_now()}
    root = _root()
    with TemporaryDirectory(dir=root, prefix=".writing-") as tmp:
        path = Path(tmp)
        write_private(path / "cases.json", cases)
        write_private(path / "meta.json", summary)
        path.rename(root / dataset_id)
    return summary


def get_dataset(dataset_id: str) -> Record:
    if dataset_id == BUILTIN:
        cases = {k: load_cases(k) for k in CORE_METRICS}
        return {**_summary(BUILTIN, "内置基准", cases), "cases": cases}
    if not DATASET_ID.fullmatch(dataset_id):
        raise FileNotFoundError
    root = _root() / dataset_id
    if root.is_symlink():
        raise FileNotFoundError
    summary = read_json(root / "meta.json")
    cases = normalize(read_json(root / "cases.json"))
    if summary.get("id") != dataset_id or fingerprint(cases) != summary.get("sha256"):
        raise DatasetError("题集版本校验失败")
    return {**summary, "cases": cases}


def list_datasets() -> list[Record]:
    builtin = get_dataset(BUILTIN)
    builtin.pop("cases")
    result = [builtin]
    for path in sorted(_root().glob("ds-*"), reverse=True):
        if not DATASET_ID.fullmatch(path.name) or path.is_symlink():
            continue
        try:
            meta = read_json(path / "meta.json")
            if meta.get("id") == path.name:
                result.append(meta)
        except (ValueError, OSError):
            continue
    return result
