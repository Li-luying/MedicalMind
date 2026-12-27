# MedicalMind 离线评测指南

用同一份题集比较两个版本时，先保存基准报告。更新模型、提示词或检索算法后重新采集，再对照报告里的题集、语料和参数。若只想检查计算公式，选择离线复算即可。真实采集中的路由、问答和评审均可能消耗模型额度。

### 如何判断达标

路由精确匹配率、文档 Recall@5 和多轮上下文准确率统一以 **≥90%** 为目标。使用舍入前的分数比较，置信区间只供参考。管理端打开历史记录、下载 Markdown 或 JSON 时均按当前目标比较，磁盘中的原始报告、预测和逐题得分保持原样。

- 单项 `target_met` 表示分数达标，`targets_met` 表示本次所选指标全部达标。
- `complete` 表示执行过程没有记录异常。兼容原有严格检查的单项 `pass` 仍同时要求分数达标和该项无执行异常。
- 生成失败的计分轮仍按未通过计算。新采集会区分回答超时、问答流程返回错误、回复为空、工具格式问题和因前序失败而未执行的轮次。只有通用异常类型的历史记录无法追溯更细的原因。报告不展示原始异常文本。

## 在管理端运行

1. 管理员登录后打开 **离线评测**（`/o/evaluations`）。默认选中内置基准，页面从服务端读取各类题目数量、对话轮数和有效追问数。
2. 使用 **快速验证** 跑每个已选类别的第一个样本。**开始评测** 一次运行该版本的全部样本。只包含检索的题集不请求语言模型。
3. 后台同一时间运行一个任务，允许离开页面后回来。可取消正在执行的任务。取消不能退回已消耗的模型额度。任务状态会区分完成、有异常、未完成和已取消。
4. 点击某项指标查看错误题号、分项统计和消融结果。若出现格式重试，展开重试明细可查看具体票次与轮次。历史报告可以下载为 Markdown 或 JSON。
5. 在报告上点击 **离线复算**，沿用该报告的预测与题集，即使顶部选中了其他题集也不改变来源。复算不会重新调用路由、回答模型、Judge 或向量库。

## 维护题集

**查看和编辑副本** 会复制当前版本，可以增删改题目和导出 JSON。**新建题集 / 上传** 支持空白录题以及下载 JSON、CSV 模板。选文件后先校验，在预览中核对数量，再点 **加入草稿**。填写名称后 **保存并选用** 创建独立版本，原题集和历史任务保留。上传、解析和保存均不会启动评测。请先保存草稿再离开页面。

- 只使用虚构或脱敏材料。开始真实采集后，模型服务将处理相关题目、同一组的上下文、生成的回答和评审所需判据。不要上传患者病历、联系方式、口令或密钥。
- 文件及保存请求分别限制为 1 MiB，使用 UTF-8，支持 BOM。每个版本合计 1 至 500 题或组，可只放一个类别。接近大小上限时建议按专题拆分。题目或单轮正文最多 2,000 字符。
- 同一类别的 ID 必须唯一，可使用字母、汉字、数字、下划线，非首字符还可使用点和短横线。相同题干及上下文重复会被拒绝。JSON 可省略 ID 让系统生成，跨版本追踪建议保留稳定 ID。
- 检索题从界面列表中选择一篇或多篇**评测语料**，按文档 ID 评分。在线用户上传的资料不会自动进入评测库。引用不存在的文档会阻止采集。
- 多轮对话每组 2 至 12 轮，依序填写用户发言。首轮只给背景，追问至少填写一个可核对的判据或关键词。含否定、信息更正、跨人或时序比较时，建议勾选强制评审。答案要满足全部判据。

### JSON 最小示例

顶层可为按类型分组的对象，也接受题目数组。数组内用 `question`、`query` 或 `turns` 区分类别。以下为格式示例，导入前应替换成自己的样本。

```json
{
  "routing": [
    {
      "id": "route_demo",
      "question": "体检单中的血压指什么？",
      "expected_agents": ["consultation_agent"]
    }
  ],
  "retrieval": [
    {
      "id": "kb_demo",
      "query": "在哪里可以查到高血压饮食管理资料？",
      "expected_doc_ids": ["lifestyle_01_lifestyle_hypertension"]
    }
  ],
  "multiturn": [
    {
      "id": "context_demo",
      "dimension": "主体区分",
      "turns": [
        {"content": "刚才提到的是我父亲的记录。"},
        {
          "content": "那份记录是谁的？",
          "context_checks": ["明确是父亲的记录，没有误认为提问者本人"],
          "expect_context_keywords": ["父亲"],
          "require_judge": true
        }
      ]
    }
  ]
}
```

路由支持 `consultation_agent`、`diagnostic_agent`、`research_agent`。导入时单角色推断为 `single_agent`，多角色推断为 `swarm`。需要对话历史的路由题可用 JSON 的 `context.recent_history`，每项需包含 `role`（user 或 assistant）和 `content`。导出再编辑可保留更多元数据。

### CSV 列说明

| 列 | 填法 |
|---|---|
| `metric`、`id`、`question` | 每行必填。类型为 routing、retrieval 或 multiturn。检索的 question 会转成 query。 |
| `expected_agents` | 路由预期角色，多个值以竖线分隔。 |
| `expected_doc_ids` | 检索的目标文档 ID，多个值以竖线分隔。 |
| `turn`、`dimension` | 同一对话共用 id，一行一轮，轮次从 1 连续递增，组内维度一致。 |
| `context_checks`、`expect_context_keywords` | 分别为上下文判据、关键词。多个值用竖线分隔。首轮留空。 |
| `require_judge` | 追问可填 1 或 true 强制评审，留空或 0、false 使用双层策略。 |

不同类别无关的列请留空。含英文逗号、引号或换行时按 CSV 标准引用字段。模板包含三类题目各一例。

## 本地运行与部署

主项目与评分环境有各自的锁文件。评分环境需要 Python 3.11 到 3.14。按仓库说明生成登录配置。准备好 BGE 向量模型缓存，或将 `BGE_ONNX_DIR` 指向同一嵌入模型的 ONNX 目录，采集进程禁止自动下载模型。执行真实问答需要配置 `LLM_API_KEY`、`LLM_BASE_URL` 和 `LLM_MODEL_NAME`。可用 `EVAL_JUDGE_MODEL_NAME` 在同一服务单独指定评审模型，默认与回答模型相同。

```bash
uv sync --extra dev
uv sync --project eval_runtime --frozen
uv run python -m mediZJ.eval.runner --metrics core --limit 1
uv run python -m mediZJ.eval.runner --metrics core --runs 3 --top-k 5 --effort high --concurrency 3
uv run python -m mediZJ.eval.runner --metrics retrieval
uv run python -m mediZJ.eval.runner --predictions "mediZJ/eval/results/<run_id>/predictions.json"
uv run python -m scripts.evaluate_retrieval_controls
```

- 核心指标可用逗号组合。命令行 `--dataset-dir` 下每个选中类型对应一个 JSON 数组文件，如 `routing_cases.json`、`retrieval_cases.json`、`multiturn_cases.json`。直接使用命令行需保留 ID，路由还需显式提供 expected_mode。Web 导入使用上文格式。
- 并发范围 1 至 6，后台固定为 1，命令行默认 2。同一对话严格串行。默认单次调用超时 240 秒，管理端任务上限 4 小时。耗时较长的自定义题集可拆成小批次。不同题集的评测不可直接比较。
- 完整执行通常返回 0。`--strict` 在完整运行但未达到配置目标时返回 1。部分异常、无效参数或不可复算返回 2，应结合状态与明细判断。旧的延迟、盲测入口仍可分别用 `--metrics latency`、`--metrics abtest`、`--score-abtest` 调用，不计入三项主指标。
- 管理端使用 `/api/evaluations`。查询、模板、报告、上传和启动均要求管理员身份，写操作另需 `X-MedicalMind-Evaluation: 1`。服务端只接受任务类型、题集 ID 或来源任务号，无浏览器传入的系统命令和存储路径。
- 结果目录默认 `mediZJ/eval/results/`，可通过进程环境 `MEDIZJ_EVAL_DIR` 设置。使用服务账号专属的持久化目录。题集保存在 `.datasets/`，任务目录保存题集副本、原始预测、报告和状态。历史列表展示最近 40 条。原始预测含问答内容，无公开下载入口。备份时应加密，不要提交到 Git 或放进静态目录。
- Compose 将评测结果放在独立的 `evaluation_data` 卷。轻量服务器的部署方式见 [单机部署](low-memory-deployment.md)。每次运行都从评测语料建立临时 Milvus Lite 库，优先使用 `mediZJ/eval/corpus/`，本地默认读取 `mediZJ/knowledge/data/documents/`。评测不重建线上索引，也不使用线上用户的 Redis 会话或 Mem0 记忆。

## 评分口径与依据

### 路由

将输入视为医疗意图，走应用的规则分解和 Lead Agent，测量任务分配。每次将执行模式、无序且去重的角色集合作为一张完整的票。默认 3 次中至少 2 次一致且与标注完全相同才通过。请求异常或格式无效的票不能支持任何选项，仍占总次数。无过半票按错误计。另报首次命中率、全部尝试均正确的比例 Pass^3、三次结果完全一致的比例。该指标不覆盖最前面的医疗与闲聊分类。

重复成功率参考 [τ-bench，ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/file/1b126cc38b8638e07bef37e7b2bb72bf-Paper-Conference.pdf)，将一致性与正确性分开参照 [Towards a Science of AI Agent Reliability，ICML 2026](https://proceedings.mlr.press/v306/rabanser26a.html)。整票过半的规则由本项目定义。

线上和评测共用路由格式校验。只有 JSON 无法解析或角色结构无效时，才在原始问题上补充格式约束，以温度 0 重试一次。同一票内不比较参考答案，成功恢复后按最终分工评分，仍无效则记为异常票。下载报告中的 `format_retries` 列出触发重试的题号和票次。

### 检索

记第 i 题标注文档集合为 Gᵢ，实际 search 返回的前 K 篇不同文档集合为 Dᵢ。Recall@K 等于逐题计算 |Dᵢ ∩ Gᵢ| / |Gᵢ| 后取平均。Precision@K 的分母固定为 K。另报命中率、MRR 和 nDCG。命中一篇不保证完整召回。对标注不全的题，未标注文档不计命中。

候选来自 Dense 和 BM25 两路，实体匹配给文档加分。每路取前 3K 个块。令 r 从 1 开始，某路缺席时该项为 0，实体分 e 在 [0,1]。默认诊断分为 `min(1, 61 × (0.5 / (60 + r_dense) + 0.5 / (60 + r_bm25)) + 0.25 × e)`，先按 RRF 取候选再加实体分。当前实现先筛块再按文档去重截断。接近阈值、两路均支持、实体及主题证据足够的块，每次查询最多取 3 个原文短段落复核语义相关度。加权排名、移除某路与过滤顺序的对照只用于分析，主分始终按实际检索结果计算。复算的 `--weights` 只调整诊断权重。

文档标注和排名评估参考 [BEIR，NeurIPS 2021](https://datasets-benchmarks-proceedings.neurips.cc/paper/2021/hash/65b9eea6e1cc6bb9f0cd2a47751a186f-Abstract-round2.html)，融合基础来自 [RRF，SIGIR 2009](https://cormack.uwaterloo.ca/cormacksigir09-rrf.pdf)，分阶段定位错误借鉴 [RAGChecker，NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/27245589131d17368cccdfa990cbf16e-Abstract-Datasets_and_Benchmarks_Track.html)。

### 多轮

采集端逐片检查正文，拦截以普通文本输出的工具标记。只有原生结构化工具调用可以执行。尚未交付正文时允许在原始上下文上禁用工具重答一次。重答次数与恢复次数另列。背景轮也检查，生成失败或重答失败会中止该组，后续应评分的追问仍留在分母内。历史复算只使用当时的采集记录，不补做模型调用。

每组有独立历史，复用应用医疗问答流程。首轮不计分。每个有标注的追问只记一票。单判据、关键词全部命中且具备前文特异信息、无明显否定冲突的回答可走规则，其余由 Judge 根据历史、回答和判据逐项检查。强制评审时直接走 Judge。评审要求所有判据满足、前后一致并回应当前追问。规则通过样本用题号与轮号的固定散列按默认 20% 概率抽检，分歧单列，抽检不追改主分。生成失败或必需的评审失败仍保留在分母中。准确率为通过的追问数除以全部计分追问数。

状态更新和历史事实区分参考 [MemoryAgentBench，ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/file/fd1eff9dd295df50a41f2521942fa31d-Paper-Conference.pdf)，逐项核验借鉴 [MedMT-Bench，EMNLP 2026 Findings](https://aclanthology.org/2026.findings-emnlp.762/)，自动评分分歧与人工复核参考 [MMedAgentBench，EMNLP 2026](https://aclanthology.org/2026.emnlp-main.469/)。当回答和评审使用同一模型时，可能对同类错误不敏感。建议在独立留出集上用其他模型及人工双评复核。

### 可复核性

采集进程保存题集指纹、配置、预测、判据结果和语料摘要。重放会校验预测与题集的指纹及 ID。评分器使用独立环境，通过 [Inspect AI](https://inspect.aisi.org.uk/metrics.html) 交叉核对投票、重复成功率和逐轮通过率，通过 [ir_measures](https://ir-measur.es/en/latest/measures.html) 交叉核对检索排名指标。重放不向评分进程转交模型密钥，阻断网络连接与域名解析。Inspect 以无生成的重放任务接收已有预测，未模拟真实问答的输出。

报告的 95% 经验区间使用固定种子抽样 2,000 次，路由与检索按题抽取，多轮按整组对话抽取。样本过少或结果全相同时不输出假精确区间。题集内主题重合、未穷尽的文档标注、模型采样和自动评审都会影响结果。展示分数只描述当前题集上的工程表现，不能作为医疗安全或临床有效性结论。
