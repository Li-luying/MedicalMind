"""
评估框架配置

阈值、模型参数、Baseline LLM 配置
"""

import os

# 参考目标只用于比较，不能参与生成预测、选取样本或给单题打分。
CORE_TARGET = 0.90
THRESHOLDS = {
    "routing_accuracy": CORE_TARGET,
    "retrieval_accuracy": CORE_TARGET,
    "single_agent_latency_max": 15.0,  # 秒
    "swarm_latency_max": 30.0,  # 秒
    "multiturn_accuracy": CORE_TARGET,
    "abtest_system_score": 4.5,
    "abtest_baseline_score": 3.9,
}

# ===== 评估参数 =====
LATENCY_RUNS = 3  # 响应时间每题重复次数
ROUTING_RUNS = 3  # 路由投票次数（多数投票）
RETRIEVAL_TOP_K = 5  # 检索返回 top-k
FUSION_WEIGHTS = (0.5, 0.5, 0.25)  # Dense、BM25 的相对权重，实体加成系数
CORE_METRICS = ("routing", "retrieval", "multiturn")

# ===== 数据集路径 =====
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
REPORTS_DIR = os.path.join(os.path.dirname(__file__), "reports")

ROUTING_CASES_PATH = os.path.join(DATA_DIR, "routing_cases.json")
RETRIEVAL_CASES_PATH = os.path.join(DATA_DIR, "retrieval_cases.json")
MULTITURN_CASES_PATH = os.path.join(DATA_DIR, "multiturn_cases.json")
ABTEST_CASES_PATH = os.path.join(DATA_DIR, "abtest_cases.json")

# ===== AB 测试 Baseline 配置 =====
# 从 .env 读取，若未配置则使用主 LLM 配置（同模型无包装）
BASELINE_LLM_API_KEY = os.getenv("BASELINE_LLM_API_KEY", os.getenv("LLM_API_KEY"))
BASELINE_LLM_BASE_URL = os.getenv("BASELINE_LLM_BASE_URL", os.getenv("LLM_BASE_URL"))
BASELINE_LLM_MODEL_NAME = os.getenv(
    "BASELINE_LLM_MODEL_NAME", os.getenv("LLM_MODEL_NAME", "gpt-4o")
)


def metric_status(
    name: str, score: float, errors: int, *, mode_accuracy: float | None = None
) -> dict[str, float | bool]:
    """按未舍入的分数判断达标。保留 pass 作为要求执行完整的严格检查。"""
    threshold = THRESHOLDS[f"{name}_accuracy"]
    met = score >= threshold
    status: dict[str, float | bool] = {
        "threshold": threshold,
        "target_met": met,
        "pass": met and errors == 0,
    }
    if name == "routing" and mode_accuracy is not None:
        status.update(mode_pass=mode_accuracy >= threshold, agent_pass=met)
    return status
