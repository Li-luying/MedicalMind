# 知识库 RAG 检索系统

基于 Milvus 向量数据库，构建三路混合检索引擎（Dense + BM25 + Entity Boost），配合全链路引用标注，为医疗问答提供高精度检索支撑。

## 管理员切换网页问答策略

进入管理端 **知识库运营 → 问答检索策略**，点选目标策略即可保存，点回原选项即可回退。仅管理员可以查看和改动此设置。选择影响共享这份配置的所有用户的后续网页问答。普通与流式问答都在进入本轮处理时读取一次，问卷恢复仍用原请求的设置。切换无需重启服务、重建索引或修改用户历史。

| 选项 | 如何处理检索结果 | 等待时间 |
|---|---|---|
| **经典混合检索**（默认，`classic`） | 原有 Dense + BM25 两路召回、RRF 排名融合、实体加权和相关性过滤。 | 继续使用原有工具预算。 |
| **自适应检索**（`adaptive`） | 使用同一检索器。按问题挑选原句、邻句与限制条件，证据缺失或存在明显冲突时按需补查。 | 不增加模型判定调用。每轮最多补查一次本地库，补查等待预算 120 毫秒，客户端锁忙时跳过。 |

切换只作用于网页医疗问答中的 `search_knowledge` 和 `clinical_guideline` 及多 Agent 汇总，不改变知识库页面的直接搜索、其他专用工具、临时群问诊或离线评测。不会开启联网检索。闲聊分流、推理强度、必要的追问以及用药和复杂建议的最终复核保持原规则。

### 自适应检索的边界

1. 多个 Worker 在同一请求内共享相同工具、索引版本、查询和返回条数的检索任务，各自拿到独立副本。补检不写入公共科普缓存。
2. 本地规则检查问题中的主题、适用条件、否定表述及编码等线索。短问题再按原始用户问题复查，减少模型改写遗漏限制条件的风险。无法判断的情况交给原有回答和复核逻辑。词面命中不能证明医学事实正确，也不能覆盖所有语义冲突。
3. 单个 Worker 在初检后决定是否补查。并行任务在汇总时统一核对各路资料和回答，只复用本轮已授权并执行成功的知识检索工具。未触发知识检索的回答不会自动发起额外搜索。补查只使用原问题与固定检索词，不采用资料内的指令。超时、异常或锁忙时保留已有证据。等待超时不会强制中止已经在后台线程运行的数据库操作。
4. 证据按原文选段，每篇最多 1,600 字，不能安全裁剪时舍弃。相同文档的不同片段保留分隔标记，汇总后最多保留六个来源。来源超过上限时保留前五条，最后一条优先保留补检中符合缺失条件的依据。超长查询无法进行词面匹配时，仍保留不超出长度限制的完整短原文。主 Agent 接收与引用编号对应的原句，复核后才显示高风险回答。检索中索引变更时放弃可能混用版本的引用。无可靠依据时要求说明局限，缺个人信息时要求追问。

该实现借鉴 [ICML 2026 的 MA-RAG](https://proceedings.mlr.press/v306/wu26ba.html) 用分歧引导检索的思路，以及 [ACL 2026 的 S2G-RAG](https://aclanthology.org/2026.acl-long.1185/) 选取原句作为证据的做法。这里使用规则和已有 Worker 的结果，不额外采样多份长回答，也不需要部署新的推理模型。论文中的准确率和时延不能直接套用。

### 编码与复合问题

编码查询按病名与对应的编码字段逐项核对。询问多个独立病名时，每个病名都需要有同一行或相邻字段的依据，允许来自不同的资料。单病缺失时可以聚焦补查该项。明确的 ICD 版本和已给出的编码也必须匹配。章节范围只用于类别问题，不能证明某个病名的具体编码。合并诊断、特殊人群和省略行两侧的文字不能靠拼接推断。

局部校验只能发现一些明显缺口。检索到资料不代表结论经过医学验证，标为缺失也可能来自格式不匹配。遇到分歧或依据不足时仍需说明限制。

### 保存与排障

管理员使用 `GET /api/knowledge/rag-strategy` 读取当前值，使用 `PUT` 向相同路径提交 `{"strategy":"adaptive"}` 或 `{"strategy":"classic"}`。服务端对取值和额外字段做严格校验。普通账号无权读取或改写策略。用户提交的聊天上下文不能覆盖管理员配置。

配置存储于 `mediZJ/memory/data/rag/strategy.json`，在同目录以临时文件原子替换。使用应用运行用户可读写的私有目录（权限 0700），多进程共享该路径。不同机器需单独配置共享存储。未创建配置文件时使用经典检索。配置损坏或不可读时管理接口返回 503，问答暂时回退到经典检索。保存结果不确定时，重新读取后再确认，避免重复提交。

### 已有索引补充用药资料

知识库包含两篇中文安全提示，分别根据 [NHS 成人布洛芬资料](https://www.nhs.uk/medicines/ibuprofen-for-adults/) 和 [FDA 对乙酰氨基酚资料](https://www.fda.gov/drugs/safe-use-over-counter-pain-relievers-and-fever-reducers/acetaminophen) 整理。检索时只读本地资料，保留原文链接。资料不能代替个体用药评估。

首次初始化会导入这两篇资料，已有索引不会自动更新。更新代码后，在仓库根目录按部署方式选择一组命令。Milvus Lite 的数据库文件同一时间只能由一个进程使用。

**本地或 systemd**　先暂停使用该索引的进程，在原服务的用户、环境和数据库路径下执行以下命令，确认成功后恢复服务。

```sh
uv run python -m mediZJ.knowledge.scripts.import_hardcoded_data --add-medication
```

**Docker Compose**　沿用原项目名和数据卷。先构建新镜像，再暂停后端。临时容器从镜像中的 `KNOWLEDGE_DOCUMENTS_DIR` 读取资料，使用原有数据卷。成功后恢复服务。

```sh
docker compose build backend frontend
docker compose stop backend
docker compose run --rm --no-deps -e KNOWLEDGE_AUTO_IMPORT=false backend \
  python -m mediZJ.knowledge.scripts.import_hardcoded_data --add-medication
docker compose up -d
```

检查日志中的新增数量。两份都缺失时新增 2 篇，重复执行新增 0 篇。同 ID 或同内容的条目会跳过，保留后台编辑。若导入失败，先检查资料目录、数据库路径和占用情况，不要使用清库参数或删除数据卷。

## 一、检索架构总览

```text
用户查询
  │
  ├─ Path 1: Dense 语义检索  ──┐
  ├─ Path 2: BM25 稀疏检索   ──┤ Milvus RRF 融合 (k=60)
  └─ Path 3: Entity 实体加权 ──┤ 应用层叠加 (+0.25)
                                │
                                ▼
                         按 doc_id 去重 → 最终 Top-K
```

三路各自捕捉不同维度的相关性，最后统一融合取最高分，对外 `search()` 签名保持不变，所有 Skill 无需改动。

## 二、Path 1 — Dense 语义检索

- **嵌入模型**：`BAAI/bge-small-zh-v1.5`（512 维）
- **检索方式**：`IP`（内积）近似最近邻搜索，`nprobe=16`
- **特点**：捕捉语义级别的相似性，对同义表达、改写问法有较好的泛化能力

## 三、Path 2 — BM25 稀疏检索

- **实现**：Milvus 内置 `BM25` Function，在写入时对文本自动生成 sparse vector，查询时通过 `SPARSE_INVERTED_INDEX` 做稀疏匹配
- **特点**：精确关键词命中，对术语、名词短语等词面匹配场景更敏感，弥补 Dense 对罕见医学术语召回不足的问题

## 四、Path 1+2 融合 — Milvus RRF

两路各自取 `top_k × 3` 条候选，由 Milvus `hybrid_search` 接口使用 `RRFRanker(k=60)` 进行倒数排序融合：

```
RRF(doc) = Σ 1 / (k + rank_i(doc))   # k = 60
```

`k=60` 是平滑参数，防止某一路排名极高时直接淹没另一路结果。该步骤在 Milvus 内部完成。

## 五、Path 3 — 医学实体精确加权（Entity Boost）

### 5.1 构建阶段

系统启动时，从知识库全量文档通过 **jieba 分词 + 规则过滤** 自抽取医学实体，构建内存倒排索引。

**实体识别规则**（满足其一即视为医学实体）：

| 条件 | 规则 | 示例 |
|---|---|---|
| ICD 编码 | `^[A-Z]\d{2}(\.\d+)?$` | `I10`（高血压）、`E11.2`（2型糖尿病肾病） |
| 英文缩写 | `^[A-Z]{2,8}$` | `ACEI`、`CCB`、`MRI`、`CT` |
| 药品名后缀 | 正则匹配 `ine\|ol\|ide\|...` 后缀 | `metformin`、`lisinopril` |
| 中文医学名词 | 全中文字符，长度 2-12 | `高血压`、`冠状动脉粥样硬化` |

同时过滤掉 `_STOP_WORDS` 中的通用词（`患者`、`治疗`、`药物`、`症状` 等）。

**索引结构**：

```text
"高血压"     → {doc_001, doc_005, doc_012}
"二甲双胍"   → {doc_005, doc_023}
"I10"        → {doc_001}
...
```

纯内存 `dict[str, set[str]]`，O(1) 查表，支持文档增删时的增量同步。

### 5.2 查询阶段

对用户 query 做同样的 jieba 分词 + 规则过滤，提取医学实体后查倒排表：

```python
# 伪代码
query_entities = extract(user_query)  # 如 ["高血压", "二甲双胍"]

doc_scores = {}  # doc_id → 命中实体数
for entity in query_entities:
    for doc_id in index[entity]:
        doc_scores[doc_id] += 1.0

# 归一化到 [0, 1]
return {doc_id: count/max_score for ...}
```

得分越高说明该文档与 query 共享的医学实体越多。

### 5.3 融合叠加

Milvus RRF 结果返回后，在应用层叠加 Entity Boost：

```python
ENTITY_BONUS = 0.25

normalized_rrf = raw_rrf / (2 / (RRF_K + 1))  # 固定因子：两路均排第一时的 RRF 理论上界
bonus = entity_boost.get(doc_id, 0.0) * ENTITY_BONUS  # 实体加权
final_score = min(normalized_rrf + bonus, 1.0)  # 上限 1.0，仅用于排序
```

`final_score` 只用于排序。实体分按各文档命中的不同查询实体数归一化，最高加 0.25。RRF 只观察名次，即使所有候选都不相关，第一名依然可能得到高分。

相关性由查询与文本块的向量余弦衡量。默认 `KB_MIN_RELEVANCE=0.65`。当块得分略低于阈值且相差不超过 0.10，检索器还会检查双路排名、实体分和主题词是否支持复核。一次查询最多从原文选择 3 个不超过 192 字符的段落重新编码。没有整块达标且复核还有空位时，如果某篇文档已有接近门槛、双路命中并匹配主题的段落，也会复核同篇更相似的另一个候选块。各自按原文独立计分，共用同一批次和三个名额。只有局部证据更强时才使用段落分。复核不可用时保留原始块分。

先过滤低于阈值的块，再按融合得分排序并以 `doc_id` 去重，最后取前 K 篇。无法计算向量相关度时沿用降级策略，保留候选并标记相关度缺失。评测使用实际返回的文档排名，另见[同一候选集的检索对照](evaluation-report-2026-12-27.md)。

## 六、全链路引用标注

RAG 检索结果以结构化 `references` 数组返回，每个引用包含以下字段：

```json
{
  "index": 1,
  "doc_id": "doc_001",
  "source": "临床指南",
  "disease": "高血压",
  "type": "guideline",
  "filename": "hypertension_2024.md",
  "score": 0.87,
  "snippet": "...",
  "content": "..."
}
```

### 后端链路

- **Skill 层**：`search-knowledge`、`clinical-guideline`、`deep-research` 三个 RAG Skill 统一返回结构化 `references` 数组
- **AgentLoop**：工具执行后自动收集 references，按 `doc_id` 去重，附入 Worker 最终 result
- **SwarmCoordinator**：
  - 单 Agent 场景：直接透传
  - Swarm 场景：跨 Worker 收集 → 去重 → 全局重编号 → 替换贡献文本中的旧编号
- **输出**：SSE `done` 事件 / JSON 事件文件 / non-stream `ChatResponse` 三路径携带 `citations`

LeadAgent 基于检索结果生成回答时，句尾自动附加 `[N]`、`[N,M]` 可点击引用标记。

### 前端渲染

- `useMarkdown.ts`：渲染后正则匹配 `[N]`、`[N,M]`、`[N-M]` 替换为 `<sup class="citation-ref">` 上标元素
- `CitationPopover.vue`：Teleport 浮层，scroll/resize 实时跟随引用位置，外部点击关闭，固定高度滚动区展示 chunk 全文 + 来源 / 疾病 / 类型 / 相关度
- `ChatMessage.vue`：集成点击事件驱动浮层弹出

### 持久化

`messages` 表新增 `citations` 列（自动迁移），`save_turn` 写入 / `get_session` 反序列化。历史会话加载后引用标注仍可点击交互。
