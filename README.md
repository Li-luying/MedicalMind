# MedicalMind

> [!TIP]
> **在线演示（Live Demo）：[https://182.92.172.79](https://182.92.172.79)**（HTTPS 已启用，登录即可体验；如需体验账号请联系作者）

MedicalMind 是一个支持多轮追问的中文健康助手。用户可以咨询健康问题、进行症状自测、查看回答依据，也可以上传检查报告，核对识别结果后再请求解读。

**Vue 3 · TypeScript · FastAPI · LangGraph · Milvus Lite · Redis · SQLite**

[**在线体验**](https://182.92.172.79) · [快速开始](#快速开始) · [问答流程](#问答流程) · [离线评测](#离线评测) · [技术文档](#技术文档)

> 本项目用于学习与研究，不能替代专业诊疗。体验时请使用虚构或脱敏信息。模型服务和启用的第三方记忆服务可能处理请求内容。

<details>
<summary>查看桌面端和手机端界面</summary>

<p>
  <img src="docs/assets/chat-desktop.png" width="72%" alt="桌面端健康咨询首页，包含示例问题、分诊和回答偏好">
  <img src="docs/assets/chat-mobile.png" width="25%" alt="手机端健康咨询首页，输入框位于底部导航上方">
</p>

</details>

## 快速开始

准备 Git、Python 3.12 或 3.13 和 Docker Compose。首次构建及启动需要下载依赖和中文嵌入模型。

```bash
git clone https://github.com/Li-luying/MedicalMind.git
cd MedicalMind
cp .env.example .env
python3 -m mediZJ.api.passwords member operator
```

按提示为两个示例账号设置密码，然后编辑 `.env`。

| 配置 | 填写方式 |
| --- | --- |
| `LLM_API_KEY`、`LLM_BASE_URL`、`LLM_MODEL_NAME` | 填写支持工具调用和流式输出的 OpenAI 兼容模型配置 |
| `MEDIZJ_PASSWORD_HASHES` | 用上一步输出的整行配置替换空值 |
| `MEDIZJ_ADMIN_USERNAME` | 填写 `operator`，让 `member` 保持普通用户权限 |

```bash
docker compose up -d --build
docker compose ps
```

图片识别可另配 `VISION_*`，跨会话召回可选配 `MEM0_API_KEY`。请勿提交 `.env`。升级已有知识库时，请[增量导入两份用药资料](docs/rag_introduction.md#已有索引补充用药资料)。

打开 [本地网页](http://localhost:5173)。用 `member` 试问「怎样改善睡眠质量」，点击回答中的引用编号查看依据。用 `operator` 打开[管理端](http://localhost:5173/o/dashboard)，可查看调用链、切换检索策略或运行评测。

<details>
<summary>本地开发与测试</summary>

安装 uv 和 Node.js 22 LTS（22.12 及以上）。沿用上面的账号和模型配置。本地未运行 Redis 时，在 `.env` 中设置 `SHORT_TERM_MEMORY_STORAGE=memory`。

```bash
# 终端一，在仓库根目录运行
uv sync --extra dev
uv run --extra dev --env-file .env python -m scripts.ensure_knowledge_base
uv run --extra dev python mediZJ/api_main.py --host 127.0.0.1

# 终端二，在仓库根目录运行
cd frontend
npm ci
npm run dev
```

在仓库根目录执行测试。下面的 Python 命令跳过外部集成和真实模型用例。

```bash
uv run --extra dev pytest -m "not integration and not slow"
cd frontend
npm run lint && npm test && npm run build
```

</details>

## 问答流程

| 用户输入 | MedicalMind 如何处理 |
| --- | --- |
| 「你好」或普通非医疗问题 | 直接交给对话模型，跳过医疗问卷和知识检索 |
| 「怎样改善睡眠质量」 | 独立科普首问提前检索，优先展示简短结论，按需查看来源 |
| 「服用布洛芬有哪些注意事项」 | 先找药物资料，再核对禁忌、合用风险和引用，复核完成后展示正文 |
| 单独描述头痛、腹痛或咽痛 | 符合条件时先显示本地问卷，答卷明确后并行检查风险、查找依据，再复核答复。[适用范围和实测](docs/chat-latency.md#常见症状问诊) |
| 症状描述或复杂追问 | 按需追问缺失信息，由咨询、诊断分析、医学研究三个角色中的一个或多个协作回答 |

- **响应速度**　网页默认低档推理。低档和自动档仅对独立寒暄及白名单内的低风险科普关闭推理。用户可以手选推理强度和回答篇幅。
- **检索依据**　经典策略用 BM25 和向量检索召回，经过 RRF 融合和医学实体加权。自适应策略还会核对证据覆盖，必要时补查一次。管理员可在「知识库运营」切换。
- **多轮记忆**　Redis 保存近期对话并增量压缩较早内容，SQLite 保存历史和个人档案。可选接入 Mem0 召回跨会话信息。

[小样本响应测试](docs/chat-latency.md#简洁回答与用药引用复测)中，默认经典检索下，睡眠和饮食两个示例首次出现正文的中位时间分别为 1.89 秒、2.27 秒。布洛芬问题先复核再显示，中位时间为 9.39 秒。每题仅测三次，未计入浏览器和公网传输。

## 离线评测

[2026-12-27 全量复测](docs/evaluation-report-2026-12-27.md) 使用 250 个合成用例。以下为当次结果，衡量特定任务表现，不能推断临床诊断准确率。

| 指标 | 样本与计分 | 结果 |
| --- | --- | ---: |
| 路由精确匹配率 | 100 题，每题投票三次，匹配执行模式与全部角色 | 92.0% |
| 文档 Recall@5 | 100 题，逐题计算前五条的召回率后取平均 | 98.0% |
| 多轮上下文追问通过率 | 50 组，113/114 个追问通过，含 1 次生成失败 | 99.1% |

管理员可在[离线评测](http://localhost:5173/o/evaluations)中上传题集、启动评测、下载逐题结果。模型采集和评审会消耗额度，已有预测可离线复算。详见[评测指南](docs/offline-evaluation.md)。

## 技术文档

| 主题 | 实现与说明 |
| --- | --- |
| 对话编排 | [主图](mediZJ/lgraph/supervisor_graph.py) · [Worker 子图](mediZJ/lgraph/agent_subgraph.py) · [首字与完整回复耗时](docs/chat-latency.md) |
| 知识库 | [混合与自适应检索](docs/rag_introduction.md) · [证据核对](mediZJ/knowledge/evidence.py) |
| 会话记忆 | [记忆架构](docs/memory-architecture.md) · [Redis 增量压缩](docs/redis-short-term-compression.md) |
| 部署 | [小内存服务器部署](docs/low-memory-deployment.md) · [回归与验收](docs/regression-acceptance.md) |

## 许可证

MIT License
