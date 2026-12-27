"""题集校验和指纹。回放只依赖标准库，不加载业务服务。"""

import hashlib
import json
import re
from pathlib import Path
from typing import Any, TypeGuard

from .config import CORE_METRICS, DATA_DIR

Record = dict[str, Any]


def fingerprint(data: Any) -> str:
    canonical = json.dumps(
        data, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    return hashlib.sha256(canonical.encode()).hexdigest()


def _text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def string_list(items: Any, *, empty: bool = False) -> TypeGuard[list[str]]:
    return (
        isinstance(items, list)
        and (empty or bool(items))
        and all(_text(x) for x in items)
    )


def annotated(index: int, turn: Record) -> bool:
    return index > 0 and bool(
        turn.get("expect_context_keywords")
        or turn.get("context_checks")
        or turn.get("annotation", "").strip()
    )


def _valid_turn(turn: Any, index: int) -> bool:
    if (
        not isinstance(turn, dict)
        or turn.get("role", "user") != "user"
        or not _text(turn.get("content"))
    ):
        return False
    if not string_list(turn.get("expect_context_keywords", []), empty=True):
        return False
    if not string_list(turn.get("context_checks", []), empty=True):
        return False
    if not isinstance(turn.get("annotation", ""), str) or not isinstance(
        turn.get("require_judge", False), bool
    ):
        return False
    refs = turn.get("expect_refers_to", "")
    return isinstance(refs, str) and all(
        re.fullmatch(r"turn_\d+", ref.strip()) and int(ref.strip()[5:]) < index
        for ref in refs.split(",")
        if ref
    )


def validate_cases(metric: str, cases: Any) -> list[Record]:
    if metric not in CORE_METRICS or not isinstance(cases, list) or not cases:
        raise ValueError(f"{metric} 需要非空 JSON 数组")
    ids = set()
    for number, case in enumerate(cases, 1):
        cid = case.get("id") if isinstance(case, dict) else None
        if (
            not isinstance(cid, str)
            or not re.fullmatch(r"[\w.-]{1,96}", cid)
            or cid in ids
        ):
            raise ValueError(f"{metric} 第 {number} 个样本 ID 无效或重复")
        ids.add(cid)
        if metric == "routing":
            agents = case.get("expected_agents")
            valid = (
                _text(case.get("question"))
                and isinstance(case.get("context", {}), dict)
                and case.get("expected_mode") in ("single_agent", "swarm")
                and string_list(agents)
                and len(agents) == len(set(agents))
                and (case["expected_mode"] != "single_agent" or len(agents) == 1)
            )
        elif metric == "retrieval":
            valid = _text(case.get("query")) and string_list(
                case.get("expected_doc_ids")
            )
        else:
            turns = case.get("turns")
            valid = (
                isinstance(turns, list)
                and all(_valid_turn(t, i) for i, t in enumerate(turns))
                and any(annotated(i, t) for i, t in enumerate(turns))
            )
        if not valid:
            raise ValueError(f"{metric} 样本 {cid} 的输入或标注无效")
    return cases


def load_cases(
    metric: str, directory: str | Path = DATA_DIR, limit: int | None = None
) -> list[Record]:
    if metric not in CORE_METRICS:
        raise ValueError("未知题集类型")
    path = Path(directory) / f"{metric}_cases.json"
    if (
        path.is_symlink()
        or not path.is_file()
        or path.stat().st_size > 16 * 1024 * 1024
    ):
        raise ValueError("题集文件不可用")
    data = json.loads(path.read_text(encoding="utf-8"))
    if limit is not None and limit < 1:
        raise ValueError("limit 必须为正数")
    return validate_cases(metric, data)[:limit]


def check_predictions(cases: list[Record], predictions: Any) -> None:
    if not isinstance(predictions, dict) or set(predictions) != {
        case["id"] for case in cases
    }:
        raise ValueError("预测与题集 ID 不一致，拒绝丢样或混用题集")
