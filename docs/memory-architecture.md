# 记忆管理架构设计

## 总体架构：三层记忆系统

```text
                    ┌─────────────────────────────────────────────┐
                    │          请求处理链路（LangGraph）             │
                    │  intent → clarify → retrieve → decompose    │
                    │         → route → worker → synthesize       │
                    └──────────────┬──────────────────────────────┘
                                   │
                    ┌──────────────┼──────────────────────────────┐
                    │              ▼                              │
                    │  ┌───────────────────────┐                  │
                    │  │     短期记忆 (STM)      │ 会话级           │
                    │  │  Redis List + String   │ TTL 1h           │
                    │  │  wm:{sid} + summary:{sid}│                 │
                    │  └───────────┬───────────┘                  │
                    │              │ 写入时增量压缩                 │
                    │              ▼                              │
                    │  ┌───────────────────────┐                  │
                    │  │    EntropyManager      │ 向量语义去重      │
                    │  │  high → 去重 → LLM摘要  │ + LLM 摘要       │
                    │  └───────────────────────┘                  │
                    │                                              │
                    │  ┌───────────────────────────────────────┐   │
                    │  │     持久化双引擎                         │   │
                    │  │  SQLite (sessions.db)    ← turn 原子写入  │   │
                    │  │  Milvus (session_vectors) ← 摘要向量索引  │   │
                    │  └───────────────────────────────────────┘   │
                    │                                              │
                    │  ┌───────────────────────┐                  │
                    │  │    长期记忆 (LTM)       │ 跨会话           │
                    │  │  Mem0 云服务            │ LLM 质量门控     │
                    │  │  + LLM 评估抽取          │ score ≥ 5 → 存  │
                    │  └───────────┬───────────┘                  │
                    │              │                              │
                    │  ┌───────────▼───────────┐                  │
                    │  │   PersonalProfile      │ 用户级           │
                    │  │   SQLite profiles 表    │ 永久存储         │
                    │  │   content + pending     │ 确认/暂存双列    │
                    │  └───────────────────────┘                  │
                    └──────────────────────────────────────────────┘
```

---

## 第一层：短期记忆（工作记忆 + 会话摘要）

### 设计目标

会话级对话历史，生命周期 = 单次会话持续时间（TTL 1 小时）。提供 Agent 推理所需的即时上下文，同时防止无限增长导致 LLM 上下文溢出。

### 存储模型

**Redis 短期记忆和压缩锁**

| Key | 类型 | 写入方式 | 内容 |
|-----|------|---------|------|
| `wm:{session_id}` | List | LPUSH（新消息在左） | 未压缩的工作记忆 JSON 消息 |
| `summary:{session_id}` | String | 增量追加（SETEX 整串替换） | 已压缩的语义摘要行 |
| `compress_lock:{session_id}` | String | SET NX PX | 本次压缩任务的 UUID |

**内存模式（降级方案，无 Redis 时生效）：**
- 纯 Python `Dict[str, ConversationHistory]`
- 会话内存含 `_uncompressed_start` 边界指针，压缩区间为 `[start, len - keep_recent)`

### 写入时增量压缩（Write-time Incremental）

写入完成后异步检查压缩条件。下面展示内存模式，Redis 细节见[短期记忆增量压缩](redis-short-term-compression.md)。

```text
add_message(user, "我头疼三天了")    ← 追加到内存消息列表
         │
         ▼
maybe_compress_incremental()
         │
         ├─ 计算可压缩区间: [uncompressed_start, len - keep_recent)
         │  keep_recent = 5（最近 5 条始终保留不动）
         │
         ├─ entropy_manager.estimate_entropy(compressible)
         │  │
         │  ├─ total_messages > 20  → high
         │  ├─ duplicate_rate > 0.15 → high（向量相似度 pairwise）
         │  ├─ avg_length > 500      → high
         │  └─ 任一触发 → 进入压缩流程
         │
         └─ high: _do_compress()
            │
            ├─ 去重（duplicate_rate > 0.1）：基于向量余弦相似度 > 0.9 的贪心过滤
            ├─ LLM 摘要：将对话历史压缩为结构化语义摘要
            │  └─ 失败降级：截断模式（每 2 条 → 1 条 [历史摘要]）
            │
            └─ 替换原区间 + 更新 _uncompressed_start 边界

         │
low: 跳过            ← 低熵不压缩，避免不必要开销
```

**Redis 模式的并发控制**

- 压缩任务先获取会话锁，由 Watchdog 定期续期。普通消息读写不等待模型执行。
- Lua 校验持有者、批次边界和摘要后，追加摘要，按本批去重前的条数裁剪，刷新 TTL 并释放锁。
- 无法生成有效语义摘要时保留原文。提交超时不重放，不执行手动裁剪。

### 读取路径

```text
_load_from_redis(session_id)
  │
  └─ Redis: 事务 Pipeline 一次取回 wm:List + summary:String
     │
     ├─ summary:String → 按行分割 JSON → 解析为 messages（时间较早，在前）
     └─ wm:List → 反转 LPUSH 顺序（最新→最旧 翻转为 最旧→最新）→ 追加到 messages 后
     └─ 返回拼接结果（摘要在前，工作记忆在后，时间正序）
```

读取时按时间顺序合并摘要和原文，解析成本与返回的数据量有关。

### 熵管理

`MemoryEntropyManager` 是跨 STM/LTM 共享的 Harness 层：

```text
                  ┌───────────────────────────────┐
                  │     MemoryEntropyManager       │
                  ├───────────────────────────────┤
                  │  embedding_client (bge-small)  │ ← 512 维语义向量
                  │  llm_client (可选，摘要压缩用)   │
                  │  dedup_threshold = 0.9         │
                  │  compression_threshold = 10    │
                  │  max_age_days = 90             │
                  ├───────────────────────────────┤
                  │  estimate_entropy(msgs) → {    │
                  │    total, duplicate_rate,      │
                  │    avg_length, entropy_level,   │
                  │    recommendations             │
                  │  }                             │
                  ├───────────────────────────────┤
                  │  deduplicate_messages(msgs)    │ ← 向量贪心去重
                  │  deduplicate_sessions(sessions)│
                  │  compress_session_history()    │ ← LLM 摘要 / 截断降级
                  │  auto_clean(msgs, max=10)      │ ← 一键熵驱动链路
                  └───────────────────────────────┘
```

### 会话生命周期

```text
创建: create_session(sid) → 内存 dict entry | Redis key 惰性创建
  │
写入: add_message(sid, role, content) → 写入 + 自动增量压缩
  │
读取: get_session(sid) → 惰性过期检查 → 返回 ConversationHistory
  │         │
  │         └─ 过期（now - last_updated > TTL）: 清除键 → 返回 None
  │
恢复: restore_session(sid, messages) → 从 SQLite 批量回填
  │    （用于服务重启后内存清空时的会话续接）
  │
清除: clear_session(sid) → 删除内存 dict | Redis 工作记忆、摘要及对应压缩锁
```

---

## 第二层：长期记忆（跨会话记忆）

### 设计目标

跨会话可复用的医学知识与交互经验。与 STM 的"本轮对话上下文"不同，LTM 回答"这个用户/这类问题以前是怎么处理的"。

### 架构

```text
每次对话完成（compose_result）
         │
         ▼
_ltm_save_task (fire-and-forget, 不阻塞主链路)
         │
         ▼
_evaluate_and_extract_memory()
         │
         ├─ LLM 评估（temperature=0.2, response_format=json_object）
         │  评估维度：
         │  ├─ stable_info[]:    稳定个人信息（年龄、病史、过敏史）
         │  ├─ medical_records[]: 病史记录（日期、症状、用药、转归）
         │  ├─ reusable_facts[]:  可复用医学事实（跨会话通用知识）
         │  ├─ score (0-10):      对话质量分
         │  └─ reason:            评分理由
         │
         └─ 分流存储:
            │
            ├─ stable_info → PersonalProfile.add_pending()
            │   (个人信息 → 待确认暂存区，用户确认后入档案)
            │
            ├─ medical_records → PersonalProfile.add_pending_records()
            │   (病史记录 → 待确认暂存区)
            │
            └─ 质量门控 → Mem0:
               │
               ├─ score < 5: SKIP (寒暄/低质量不进 Mem0)
               │
               └─ score >= 5: PASS → Mem0.add()
                   │  reusable_facts 经 LLM 拆解为独立事实
                   │  搜索时自动向量匹配 + 去重
                   └─ 5s 超时，失败静默降级
```

### 为什么 Mem0 + LLM 评估双门控而非直接原始存储

1. **Mem0 成本约束**：每次 add 产生服务端 embedding + 存储开销，低质量对话（寒暄/无关话题）不应占据配额
2. **检索相关性**：非结构化 dump 导致搜索结果含噪声；通过 LLM 提取关键事实（"用户对青霉素过敏"而非"用户说今天天气不错然后顺便问头痛怎么办"）
3. **脱敏与隐私**：Mem0 存储的是结构化事实，不含原始对话文本

### 检索路径

```text
supervisor_graph._retrieve_memories()
         │
         ├─ recent_history  ← STM.get_recent_messages()  本地，快速
         │
         ├─ intent == "others": 跳过 Mem0（寒暄无需历史）
         │
         └─ intent == "medical":
            │
            └─ LTM.search_similar_sessions(query, limit=3)
               │
               ├─ Mem0.search() → 5s 超时
               ├─ entropy_manager.deduplicate_sessions() → 向量去重
               └─ 注入 LeadAgent 任务分解 prompt
```

---

## 第三层：个人健康档案（PersonalProfile）

### 设计目标

跨会话累积的用户健康画像，永久存储，随使用逐步完善。与 LTM 的区别：LTM 是"这个用户以前问过什么问题"，档案是"这个用户是谁（年龄/性别/病史/过敏史）"。

### 数据模型

**SQLite `profiles` 表：**

| 列 | 类型 | 内容 |
|----|------|------|
| `user_id` | TEXT PK | 用户 ID |
| `content` | TEXT | 已确认档案正文（Markdown） |
| `pending` | TEXT | 待确认暂存区（Markdown） |
| `updated_at` | TEXT | 最后更新时间 |

**content 列 Markdown 结构：**

```markdown
# 患者档案

## 个人信息
- 年龄：28岁
- 性别：女
- 过敏史：青霉素过敏

## 病史记录
- [2024-03] 感冒：发烧、流涕，持续约一周，用药：布洛芬，已康复
- [2025-01] 高血压：收缩压160，持续约两月，用药：硝苯地平，好转中
```

**pending 列 Markdown 结构：**

```markdown
# 待确认信息

- [信息]过敏史：青霉素（2025-06-01 提取，置信度：高）
- [病史][2025-03] 糖尿病（2025-06-01 提取）
```

### 双区模式（content + pending）

```text
                     LLM 评估输出
                          │
            ┌─────────────┼─────────────┐
            ▼             ▼             ▼
      stable_info    medical_records   reusable_facts
      (个人信息)       (病史记录)        (跨会话事实)
            │             │                │
            ▼             ▼                ▼
       add_pending()  add_pending_records()  Mem0
            │             │
            └──────┬──────┘
                   ▼
            待确认暂存区 (pending 列)
                   │
          ┌────────┼────────┐
          ▼                 ▼
   confirm_pending()   dismiss_pending()
   (用户确认)            (用户丢弃)
          │
          ▼
    content 列 (已确认档案)
```

**为什么需要 pending 区？**

1. **LLM 提取不可靠**：模型可能从对话中误提取信息（"我朋友对青霉素过敏"→ 不能记为用户的过敏史）
2. **用户可控感**：医疗场景下，用户应有权审查和确认系统自动推断的敏感健康信息
3. **审计可追溯**：pending 条目含提取日期和置信度，管理端可审查

### 注入 Agent 上下文的路径

```text
SwarmCoordinator 初始化:
  personal_text = PersonalProfile.to_text()  ← 仅已确认信息
  worker.user_context = personal_text         ← 注入所有 Worker
  lead_agent 通过 assessment_user.j2 获取    ← 注入任务分解 prompt

AgentSubGraph._prepare_messages():
  if worker.user_context:
      messages.append({"role": "system", "content": "## 用户档案\n{user_context}"})
```

---

## 跨层交互时序

以一次完整问答为例，展示三层记忆如何协作：

```text
时间轴 ──────────────────────────────────────────────────────────────►

[用户: "我头痛3天了，之前开过布洛芬"]
        │
        ▼
1. inent_classify → medical (非寒暄)
        │
        ▼
2. retrieve_memories
   ├─ STM: 取本会话全部消息 (recent_history)
   ├─ PersonalProfile: to_text() → "## 个人信息\n- 过敏史: 青霉素过敏\n## 病史记录\n- [2025-01] 偏头痛..."
   └─ LTM: search_similar_sessions("头痛3天 布洛芬") → 3 条相似历史
        │
        ▼
3. clarify (结合档案 + 历史 → 判断是否需追问)
   → 已知过敏史为青霉素，追问: 是否服用过布洛芬？剂量？
        │
        ▼
4. assess_decompose (注入档案 + 历史 + 澄清信息)
   → 分解为 [诊断子任务, 用药指导子任务]
        │
        ▼
5. Worker 并行执行 (AgentSubGraph)
   每个 Worker.system prompt 注入: "## 用户档案\n- 过敏史: 青霉素过敏\n## 已知病史\n..."
        │
        ▼
6. synthesize → final_answer + suggestions
        │
        ▼
7. compose_result → fire-and-forget
   └─ _evaluate_and_extract_memory()
      ├─ stable_info: [{key: "症状", value: "头痛"}]
      ├─ medical_records: [{date: "2025-06", description: "头痛"}]
      └─ reusable_facts: [{fact: "患者对布洛芬无不良反应"}]
         │
         ├─ stable_info → PersonalProfile.add_pending() ← 等待用户确认
         ├─ medical_records → PersonalProfile.add_pending_records()
         └─ score ≥ 5? → Mem0.add("患者对布洛芬无不良反应")
```

---

## 关键设计决策

### 1. 压缩在写入时而非读取时

- **优势**：读取无需等待 Embedding 编码或 LLM 摘要生成
- **代价**：后台熵检查需要计算资源，低熵时跳过摘要生成

### 2. 三层分离、各司其职

| 层级 | 存储 | 生命周期 | 内容语义 | 检索方式 |
|------|------|---------|---------|---------|
| STM | Redis/memory | 会话级 (1h TTL) | 本轮对话上下文 | 时间序列 |
| LTM | Mem0 云服务 | 跨会话 (永久) | 可复用医学事实 | 向量相似度 |
| 档案 | SQLite | 用户级 (永久) | 用户画像 + 病史 | 直接读取 |

三者不重叠：STM 回答"刚才说了什么"，LTM 回答"以前类似的怎么处理的"，档案回答"这个用户是谁"。

### 3. pending/confirmed 双区制

AI 自动提取的信息不进档案正文，先进 pending 暂存区。用户确认后才迁移到 content 列。防止 LLM 幻觉污染用户健康数据。

### 4. Mem0 作为可选项

未配置 `MEM0_API_KEY` 时优雅降级：仅使用 STM + PersonalProfile。不因为缺少云服务阻断核心对话链路。

### 5. Embedding 模型进程级共享

`load_embedding_model()` 使用 `@lru_cache(maxsize=4)` 缓存，STM 的 EntropyManager、SessionVectorStore、知识库的 MedicalKnowledgeBase 共享同一 SentenceTransformer 实例，避免重复加载占用多倍内存。

---

## 配置项

```bash
# .env
MEM0_API_KEY=                 # Mem0 长期记忆服务（可选）
EMBEDDING_MODEL_NAME=BAAI/bge-small-zh-v1.5  # 共享 embedding 模型

# 短期记忆
# Docker Compose 默认启用 Redis；本机未配置时使用内存模式
SHORT_TERM_MEMORY_STORAGE=redis       # "memory" 或 "redis"
SHORT_TERM_MEMORY_TTL=3600            # 秒
REDIS_HOST=redis                       # 本机直接启动时通常为 localhost
REDIS_PORT=6379
REDIS_DB=0
REDIS_PASSWORD=
```
