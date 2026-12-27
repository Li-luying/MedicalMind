"""本机私有快照与可公开给管理员的评测报告分开存放。"""

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any
from uuid import uuid4

from .config import CORE_METRICS, DATA_DIR, RESULTS_DIR
from .datasets import Record, check_predictions, fingerprint, load_cases

SCHEMA = 1
RUN_ID = re.compile(r"[0-9]{8}T[0-9]{6}Z-[0-9a-f]{12}")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-") + uuid4().hex[:12]


def results_root() -> Path:
    return Path(os.getenv("MEDIZJ_EVAL_DIR") or RESULTS_DIR).resolve()


def write_private(path: Path, value: Any) -> None:
    """同一文件系统内原子替换，避免轮询读到半份快照。"""
    text = (
        value
        if isinstance(value, str)
        else json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
    )
    with NamedTemporaryFile(
        mode="w", dir=path.parent, encoding="utf-8", delete=False
    ) as tmp:
        name = Path(tmp.name)
        try:
            tmp.write(text)
            tmp.flush()
            tmp.close()
            name.replace(path)
        finally:
            name.unlink(missing_ok=True)


def read_json(path: Path) -> Record:
    if path.is_symlink() or path.stat().st_size > 48 * 1024 * 1024:
        raise ValueError("评测文件无效或过大")
    result = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(result, dict):
        raise ValueError("需要 JSON 对象")
    return result


def save_snapshot(
    path: Path, settings: Record, cases: Record, predictions: Record
) -> None:
    body = {
        "schema_version": SCHEMA,
        "settings": settings,
        "dataset_hashes": {name: fingerprint(cases[name]) for name in predictions},
        "predictions": predictions,
    }
    write_private(path, {**body, "sha256": fingerprint(body)})


def load_snapshot(
    path: Path, dataset_dir: str | Path = DATA_DIR
) -> tuple[Record, Record]:
    snapshot = read_json(path)
    digest = snapshot.pop("sha256", None)
    if snapshot.get("schema_version") != SCHEMA or digest != fingerprint(snapshot):
        raise ValueError("快照版本或校验值不匹配")
    preds, config = snapshot["predictions"], snapshot["settings"]
    if (
        not preds
        or set(preds) - set(CORE_METRICS)
        or set(preds) != set(config["metrics"])
    ):
        raise ValueError("快照缺少已选指标")
    for name, bound in (("runs", 11), ("top_k", 100), ("audit_percent", 100)):
        value = config[name]
        if (
            type(value) is not int
            or not (0 if name == "audit_percent" else 1) <= value <= bound
        ):
            raise ValueError("快照配置无效")
    datasets = {}
    for metric, rows in preds.items():
        cases = load_cases(metric, dataset_dir, config["limit"])
        if fingerprint(cases) != snapshot["dataset_hashes"][metric]:
            raise ValueError(f"{metric} 当前题集与采集时不一致，无法复算")
        check_predictions(cases, rows)
        datasets[metric] = cases
    snapshot["sha256"] = digest
    return snapshot, datasets
