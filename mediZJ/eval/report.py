"""统一输出到 JSON 和 Markdown；不在报告中复制回答、提示词或账号信息。"""

import random
from pathlib import Path

from .archive import SCHEMA, utc_now, write_private
from .datasets import Record

LABELS = {
    "routing": "路由 Agent 精确匹配率",
    "retrieval": "文档召回率",
    "multiturn": "多轮上下文理解准确率",
}
REASONS = {
    "no_majority": "无过半票",
    "missing_agent": "漏选",
    "extra_agent": "多选",
    "mode": "执行模式错误",
    "wrong_agent": "选错 Agent",
    "missing_fact": "遗漏前文事实",
    "stale_state": "未更新状态",
    "wrong_subject": "混淆主体",
    "irrelevant": "未回应追问",
    "contradiction": "与上文矛盾",
    "candidate": "候选未召回",
    "ranking": "排序或截断",
    "gate": "语义门控",
    "unresolved": "排名未能复现",
    "judge_error": "评审失败",
    "generation_error": "生成失败",
}

REFERENCES = [
    (
        "路由",
        "τ-bench · ICLR 2025",
        "重复运行全部成功率 Pass^k",
        "https://proceedings.iclr.cc/paper_files/paper/2025/file/1b126cc38b8638e07bef37e7b2bb72bf-Paper-Conference.pdf",
    ),
    (
        "稳定性",
        "Towards a Science of AI Agent Reliability · ICML 2026",
        "将一致性与正确性分开分析",
        "https://proceedings.mlr.press/v306/rabanser26a.html",
    ),
    (
        "检索",
        "BEIR · NeurIPS 2021 Datasets and Benchmarks",
        "文档标注与排名指标",
        "https://datasets-benchmarks-proceedings.neurips.cc/paper/2021/hash/65b9eea6e1cc6bb9f0cd2a47751a186f-Abstract-round2.html",
    ),
    (
        "排序",
        "Reciprocal Rank Fusion · SIGIR 2009",
        "采用排名倒数融合，在项目内另加实体权重",
        "https://cormack.uwaterloo.ca/cormacksigir09-rrf.pdf",
    ),
    (
        "检索诊断",
        "RAGChecker · NeurIPS 2024",
        "按文档诊断候选、重排与门控",
        "https://proceedings.neurips.cc/paper_files/paper/2024/hash/27245589131d17368cccdfa990cbf16e-Abstract-Datasets_and_Benchmarks_Track.html",
    ),
    (
        "状态更新",
        "MemoryAgentBench · ICLR 2026",
        "区分历史事实与最新状态",
        "https://proceedings.iclr.cc/paper_files/paper/2026/file/fd1eff9dd295df50a41f2521942fa31d-Paper-Conference.pdf",
    ),
    (
        "多轮",
        "MedMT-Bench · EMNLP 2026 Findings",
        "按样本制定判断条件并逐项核对",
        "https://aclanthology.org/2026.findings-emnlp.762/",
    ),
    (
        "评审校验",
        "MMedAgentBench · EMNLP 2026",
        "区分自动匹配、评审分歧与人工核验",
        "https://aclanthology.org/2026.emnlp-main.469/",
    ),
]


def _interval(name: str, rows: list[Record]) -> list[float] | None:
    """以题或整组会话为重采样单位，保留会话内相关性。"""
    if len(rows) < 2:
        return None
    if name == "routing":
        pairs = [(float(r["comparison"]["agent_exact_match"]), 1) for r in rows]
    elif name == "retrieval":
        pairs = [(r["metrics"]["recall"], 1) for r in rows]
    else:
        pairs = [(r["passed_checks"], r["total_checks"]) for r in rows]
    if len({a / b for a, b in pairs}) == 1:
        return None  # 全同结果的经验 bootstrap 会产生虚假的零宽区间。
    rng = random.Random(42)
    estimates = []
    for _ in range(2000):
        sample = rng.choices(pairs, k=len(pairs))
        estimates.append(sum(p[0] for p in sample) / sum(p[1] for p in sample))
    estimates.sort()
    return [estimates[49], estimates[1949]]


def _ids(ids: list[str]) -> str:
    return "、".join(f"\x60{s}\x60" for s in ids) or "无"


def _line_counts(counts: Record) -> str:
    return "，".join(f"{REASONS.get(k, k)} {v}" for k, v in counts.items()) or "无"


def _routing(r: Record) -> list[str]:
    n = r["runs"]
    return [
        "## 路由与稳定性",
        "",
        f"每题执行 {n} 次。以模式和无序 Agent 集合作为一票，超过半数且与标注完全一致才算正确。"
        "评测从医疗任务分解开始，覆盖规则分解和 Lead Agent，不包含前置医疗意图分类。",
        "",
        f"- 首次准确率 {r['first_exact_accuracy']:.2%}，投票后变化 {r['vote_gain'] * 100:+.2f} 个百分点。",
        f"- 模式命中 {r['mode_accuracy']:.2%}，Agent 精确率 {r['agent_precision']:.2%}，Agent 召回率 {r['agent_recall']:.2%}。",
        f"- Pass^{n} 为 {r['pass_all']:.2%}，完全一致率为 {r['consistency']:.2%}，无过半票 {r['no_majority']} 题。",
        f"- 规则分解 {r['sources'].get('rule', 0)} 次，模型分解 {r['sources'].get('llm', 0)} 次，执行异常 {r['errors']} 次。",
        *(
            [
                f"- 其中 {sum(map(len, r['format_retries'].values()))} 票出现格式错误并各重试一次，"
                f"{r['format_recovered']} 票恢复为有效输出。恢复后的分工仍按原标注评分，不增加票数。",
                "- 格式重试题号和票次为 "
                + "，".join(
                    f"{case} 第{'、'.join(map(str, attempts))}票"
                    for case, attempts in r["format_retries"].items()
                )
                + "。",
            ]
            if r.get("format_retries")
            else []
        ),
        f"- 错误分布为{_line_counts(r['failures'])}。",
        "",
        "| 待复核题目 | 参考模式与 Agent | 多数决策 | 最高票数 | 异常票次 |",
        "|---|---|---|---:|---|",
        *[
            f"| {d['case_id']} | {c['expected_mode']} · {', '.join(c['expected_agents'])} | "
            f"{c['actual_mode']} · {', '.join(c['actual_agents']) or '无'} | {d['voted_result']['vote_count']}/{n} |"
            f" {'、'.join(map(str, d['invalid_attempts'])) or '无'} |"
            for d in r["details"]
            if not (c := d["comparison"])["agent_exact_match"] or d["invalid_attempts"]
        ],
    ]


def _retrieval(r: Record) -> list[str]:
    n = r["top_k"]
    profiles = {
        "dense": "向量",
        "bm25": "BM25",
        "rrf": "等权 RRF",
        "weighted": "加权 RRF + 实体",
        "document_first": "对照 · 先去重截断再过滤",
        "chunk_first": "对照 · 先过滤再去重（不复核段落）",
    }
    rows = [
        "## 检索与归因",
        "",
        f"主指标来自实际 search() 返回的前 {n} 篇去重文档，逐题计算召回率再取均值。"
        f"共 {r['hits']} 题至少命中一篇。精确率以 K 为分母，不足 K 的空位按未命中处理。",
        "",
        f"| 排名来源 | Recall@{n} | Precision@{n} | MRR@{n} | 命中率 |",
        "|---|---:|---:|---:|---:|",
        f"| 原生检索 | {r['avg_recall']:.2%} | {r['avg_precision']:.2%} | {r['avg_mrr']:.4f} | {r['hit_rate']:.2%} |",
    ]
    for key, v in r["variants"].items():
        rows.append(
            f"| {profiles[key]} | {v['recall']:.2%} | {v['precision']:.2%} | {v['mrr']:.4f} | {v['hit']:.2%} |"
        )
    rows.extend(
        [
            "",
            f"- 原生 nDCG@{n} 为 {r['avg_ndcg']:.4f}。可复算候选的样本共 {r['variant_cases']} 题。",
            f"- 离线权重按向量、BM25、实体系数依次为 {', '.join(map(str, r['weights']))}。"
            f"加权排名与原生排名不一致的有 {r['ranking_differences']} 题。",
            f"- 未命中文档归因为{_line_counts(r['losses'])}。",
        ]
    )
    if r["candidate_recall"] is not None:
        thresholds = ", ".join(map(str, r["min_relevances"]))
        rows.append(
            f"- 余弦门槛 {thresholds}。共标注 {r['unique_gold_docs']} 篇不同文档。"
            f"两路检索和实体同时支持时，共重新编码 {r['passages_checked']} 个短段落。"
        )
        if "chunk_first" in r["variants"]:
            rows.append(
                "- 两组过滤顺序对照都使用原始等权 RRF 和实体加成，不做段落复核。"
                "加权融合可使用已采集的段落分。单路和等权 RRF 不使用段落分。"
            )
        rows.append(
            f"- 两路前 3K 候选并集的宏平均召回率为 {r['candidate_recall']:.2%}，"
            f"因语义门控未命中的标注文档占全部有效标注的 {r['filter_loss_rate']:.2%}。"
        )
    rows.extend(
        [
            "",
            "以上对照使用相同候选，不改变系统检索配置。"
            "以下按标注文档 ID 计分，语义相近但未标注的其他资料不会记为命中。",
            "",
            "| 未完全召回 | 缺少的文档 | 归因 |",
            "|---|---|---|",
            *[
                f"| {d['case_id']} | {_ids(d['missing_doc_ids'])} | "
                f"{'、'.join(REASONS[k] for k in d.get('losses', {}).values()) or '采集异常'} |"
                for d in r["details"]
                if d["missing_doc_ids"]
            ],
        ]
    )
    return rows


def _multiturn(r: Record) -> list[str]:
    return [
        "## 多轮上下文",
        "",
        f"共 {r['total_cases']} 组对话、{r['total_turns']} 轮。排除首轮与无标注轮次 {r['skipped']} 轮。"
        "每组独立，按顺序使用本组历史，评分只衡量上下文关联能力。",
        "",
        f"- 规则通过 {r['keyword_passes']} 轮，需评审 {r['judge_required']} 轮，"
        f"含抽检共请求 Judge {r['judge_calls']} 次，评审异常 {r['judge_errors']} 次。",
        *(
            [
                f"- 包含背景轮的全部对话中，发现 {r['tool_text_retries']} 次非结构化工具输出需要重答，"
                f"其中 {r['tool_text_recovered']} 次恢复有效正文。"
            ]
            if r.get("tool_text_retries")
            else []
        ),
        f"- 已复核 {r['audited']} 个规则通过样本，发现 {r['disagreements']} 个分歧。"
        "抽检用于估计分歧，不追溯更改规则得分。尚未进行人工或临床专家复核。",
        f"- 失败分布为{_line_counts(r['failures'])}。",
        "",
        "| 能力 | 通过 / 追问 | 准确率 |",
        "|---|---:|---:|",
        *[
            f"| {k} | {v['passed']} / {v['total']} | {v['passed'] / v['total']:.2%} |"
            for k, v in r["by_dimension"].items()
        ],
        "",
        *(
            ["| 未通过或抽检分歧 | 轮次（从 1 起） | 原因 |", "|---|---:|---|"]
            if r["failures"] or r["disagreements"] or r["errors"]
            else ["本轮未发现失败或抽检分歧。"]
        ),
        *[
            f"| {case['case_id']} | {turn['turn_index'] + 1} | "
            f"{turn.get('error_detail') or REASONS.get(turn.get('error') or turn.get('judge', {}).get('error'), '执行异常')} |"
            for case in r["details"]
            for turn in case["turn_results"]
            if turn["passed"] is False
            or turn.get("error")
            or (turn.get("audit") and turn.get("judge", {}).get("error") != "none")
        ],
    ]


def markdown(report: Record) -> str:
    config, engine = report["settings"], report["engine"]
    label = "快照复算" if report["mode"] == "replay" else "真实采集"
    scope = (
        f"每项前 {config['limit']} 个样本的快速验证"
        if config.get("limit")
        else "所选题集全部样本"
    )
    lines = [
        "# MedicalMind 离线评测报告",
        "",
        f"{label} · {scope} · {report['created_at']} · \x60{report['run_id']}\x60",
        "",
        f"评测引擎使用 Inspect AI {engine['inspect_ai']} 和 ir_measures {engine['ir_measures']}。"
        "评分过程不调用外部模型。达标按未舍入的分数和当前目标判断，执行异常单独列出。",
        "",
        "| 核心指标 | 样本 | 实测 | 95% 区间 | 参考目标 | 分数达标 | 执行异常 |",
        "|---|---:|---:|---|---:|---|---:|",
    ]
    for key, result in report["results"].items():
        label = LABELS[key] + (f"@{result['top_k']}" if key == "retrieval" else "")
        bounds = result["interval"]
        ci = f"{bounds[0]:.1%} – {bounds[1]:.1%}" if bounds else "不估计"
        status = "是" if result["target_met"] else "否"
        errors = result["errors"] + result.get("channel_errors", 0)
        sample = f"{result['total_cases']} 题"
        if key == "multiturn":
            sample = f"{result['passed_checks']} / {result['total_checks']} 轮"
        if key == "routing":
            sample = f"{result['correct']} / {result['total_cases']} 题"
        lines.append(
            f"| {label} | {sample} | {result['score']:.2%} | {ci} | ≥{result['threshold']:.1%} | {status} | {errors} 次 |"
        )
    lines.extend(
        [
            "",
            "区间按题或整组对话有放回重采样 2,000 次，固定随机种子 42。样本少于两组或所有组得分相同时不估计区间。"
            "小样本、重复主题和自动评审会限制外推。结果不代表临床诊断准确性。",
            "",
            "## 采集条件",
            "",
            f"- 采集时间 {config.get('collected_at', '未记录')}，"
            f"采集耗时 {config.get('duration', 0):.1f} 秒。",
        ]
    )
    if config.get("dataset_name"):
        lines.append(
            f"- 使用题集 {config['dataset_name']}（版本 {config['dataset_id']}），完整题集 SHA-256 {config['dataset_sha256']}。"
        )
    if config.get("model"):
        lines.append(
            f"- 回答模型 {config['model']}，推理强度 {config['effort']}，温度 {config.get('temperature', '默认')}。"
        )
    if "routing_temperature" in config:
        lines.append(
            f"- 任务分解温度 {config['routing_temperature']}，路由模板 SHA-256 {config['routing_prompt_sha256']}。"
        )
    if config.get("judge_model"):
        lines.append(
            f"- 评审模型 {config['judge_model']}，规则抽检概率 {config['audit_percent']}%。"
        )
        if config["judge_model"] == config.get("model"):
            lines.append("- 回答和评审使用同一模型，存在同源偏差。")
    if kb := config.get("knowledge"):
        lines.append(
            f"- 隔离知识库包含 {kb['documents']} 份文档、{kb['chunks']} 个块，编码模型 {kb['embedding']}。"
        )
        lines.append(f"- 文档集 SHA-256 {kb['corpus_sha256']}")
    if report.get("source_id"):
        lines.append(f"- 复算来源 {report['source_id']}")
    for key, result in report["results"].items():
        lines.extend(
            [
                "",
                *{
                    "routing": _routing,
                    "retrieval": _retrieval,
                    "multiturn": _multiturn,
                }[key](result),
            ]
        )
    lines.extend(
        [
            "",
            "## 方法依据",
            "",
            "使用 MedicalMind 自有题集和业务链路。下列工作提供评测方法，未复用其成绩。",
            "",
            *[
                f"- {area}参考 [{paper}]({url})，{method}。"
                for area, paper, method, url in REFERENCES
            ],
            "",
            "## 复现标识",
            "",
            f"- 预测 SHA-256 \x60{report['snapshot_sha256']}\x60",
            *[
                f"- {LABELS[name]}题集 SHA-256 \x60{digest}\x60"
                for name, digest in report["dataset_hashes"].items()
            ],
        ]
    )
    return "\n".join(lines) + "\n"


def finish(
    directory: Path, snapshot: Record, scoring: Record, mode: str, source_id: str | None
) -> Record:
    results = scoring["results"]
    for name, result in results.items():
        result["interval"] = _interval(name, result["details"])
    report = {
        "schema_version": SCHEMA,
        "run_id": directory.name,
        "created_at": utc_now(),
        "mode": mode,
        "source_id": source_id,
        "settings": snapshot["settings"],
        "engine": scoring["engine"],
        "snapshot_sha256": snapshot["sha256"],
        "dataset_hashes": snapshot["dataset_hashes"],
        "results": results,
        "targets_met": all(r["target_met"] for r in results.values()),
        "complete": not any(
            r["errors"] or r.get("channel_errors") for r in results.values()
        ),
    }
    write_private(directory / "report.md", markdown(report))
    write_private(directory / "report.json", report)
    return report
