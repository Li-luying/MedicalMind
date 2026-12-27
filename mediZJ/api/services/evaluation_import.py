"""浏览器导入的仅为有界的 UTF-8 文本，文件名、目录和执行参数不参与解析。"""

import csv
import io
import json
from typing import Any

from mediZJ.eval.datasets import Record, load_cases

from .evaluation_datasets import DatasetError, normalize

COLUMNS = (
    "metric",
    "id",
    "question",
    "expected_agents",
    "expected_doc_ids",
    "turn",
    "context_checks",
    "expect_context_keywords",
    "dimension",
    "require_judge",
)


def template(format: str) -> str:
    route = load_cases("routing")[0]
    doc = load_cases("retrieval")[0]
    conversation = load_cases("multiturn")[0]
    if format == "json":
        examples = {"routing": [route], "retrieval": [doc], "multiturn": [conversation]}
        return json.dumps(examples, ensure_ascii=False, indent=2)
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=COLUMNS)
    writer.writeheader()
    writer.writerow(
        {
            "metric": "routing",
            "id": route["id"],
            "question": route["question"],
            "expected_agents": "|".join(route["expected_agents"]),
        }
    )
    writer.writerow(
        {
            "metric": "retrieval",
            "id": doc["id"],
            "question": doc["query"],
            "expected_doc_ids": "|".join(doc["expected_doc_ids"]),
        }
    )
    for i, turn in enumerate(conversation["turns"], 1):
        writer.writerow(
            {
                "metric": "multiturn",
                "id": conversation["id"],
                "question": turn["content"],
                "turn": i,
                "context_checks": "|".join(
                    turn.get("context_checks")
                    or ([turn["annotation"]] if turn.get("annotation") else [])
                ),
                "expect_context_keywords": "|".join(
                    turn.get("expect_context_keywords", [])
                ),
                "dimension": conversation.get("dimension", "其他"),
                "require_judge": int(turn.get("require_judge", False)),
            }
        )
    return "\ufeff" + out.getvalue()


def _cells(value: str) -> list[str]:
    return [v.strip() for v in value.split("|")] if value else []


def _from_csv(text: str) -> Record:
    reader = csv.DictReader(io.StringIO(text, newline=""), strict=True)
    names = reader.fieldnames or []
    if (
        len(names) != len(set(names))
        or set(names) - set(COLUMNS)
        or not {"metric", "id", "question"} <= set(names)
    ):
        raise DatasetError("CSV 表头不完整、未知或重复，请参考模板")
    data: Record = {"routing": [], "retrieval": [], "multiturn": []}
    groups: dict[str, Record] = {}
    for raw in reader:
        line = reader.line_num
        if None in raw or None in raw.values():
            raise DatasetError(f"CSV 第 {line} 行的列数不正确")
        row = {k: (raw.get(k) or "").strip() for k in COLUMNS}
        kind, cid, question = row["metric"], row["id"], row["question"]
        if not cid or not question or kind not in data:
            raise DatasetError(f"CSV 第 {line} 行缺少类型、题号或问题")
        if kind in ("routing", "retrieval"):
            field = "expected_agents" if kind == "routing" else "expected_doc_ids"
            if not row[field] or any(row[k] for k in COLUMNS[3:] if k != field):
                raise DatasetError(
                    f"CSV 第 {line} 行只需填写类型、题号、问题和 {field}"
                )
            data[kind].append(
                {
                    "id": cid,
                    ("question" if kind == "routing" else "query"): question,
                    field: _cells(row[field]),
                }
            )
            continue
        if (
            row["expected_agents"]
            or row["expected_doc_ids"]
            or row["require_judge"].lower() not in ("", "true", "false", "1", "0")
        ):
            raise DatasetError(f"CSV 第 {line} 行的多轮标注或评审开关有误")
        if cid not in groups:
            groups[cid] = {
                "id": cid,
                "dimension": row["dimension"] or "其他",
                "turns": [],
            }
            data[kind].append(groups[cid])
        group = groups[cid]
        if row["turn"] != str(len(group["turns"]) + 1) or (
            row["dimension"] and row["dimension"] != group["dimension"]
        ):
            raise DatasetError(
                f"CSV 第 {line} 行请从 1 起按顺序填写轮次，组内维度需一致"
            )
        group["turns"].append(
            {
                "content": question,
                "context_checks": _cells(row["context_checks"]),
                "expect_context_keywords": _cells(row["expect_context_keywords"]),
                "require_judge": row["require_judge"].lower() in ("1", "true"),
            }
        )
    return data


def _no_duplicate_fields(pairs: list[tuple[str, Any]]) -> Record:
    row = dict(pairs)
    if len(row) != len(pairs):
        raise DatasetError("JSON 存在重复字段")
    return row


def _reject_constant(_: str) -> None:
    raise DatasetError("JSON 不允许非有限数值")


def decode(raw: bytes, format: str = "json") -> Any:
    try:
        text = raw.decode("utf-8-sig")
        if "\0" in text:
            raise DatasetError("请上传 UTF-8 文本文件")
        if format == "csv":
            return _from_csv(text)
        return json.loads(
            text,
            object_pairs_hook=_no_duplicate_fields,
            parse_constant=_reject_constant,
        )
    except DatasetError:
        raise
    except json.JSONDecodeError as exc:
        raise DatasetError(
            f"JSON 第 {exc.lineno} 行第 {exc.colno} 列格式错误"
        ) from None
    except (ValueError, csv.Error, RecursionError):
        raise DatasetError("无法解析文件，请检查编码、表头和嵌套层级") from None


def parse_upload(raw: bytes, format: str) -> Record:
    data = decode(raw, format)
    if isinstance(data, dict) and "cases" in data and set(data) <= {"cases", "name"}:
        data = data["cases"]
    return normalize(data)
