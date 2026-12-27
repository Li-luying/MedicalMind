# Redis 短期记忆增量压缩

适用于多个 Uvicorn Worker 或多个应用实例共享**同一个 Redis 实例、同一个逻辑库**的部署。压缩期间，问诊可以继续读写。一次成功提交只删除本批已生成摘要的原始消息。

## 数据与配置

| 键 | 类型 | 内容 |
| --- | --- | --- |
| `wm:{session_id}` | List | `LPUSH` 写入 JSON 消息，左端最新 |
| `summary:{session_id}` | String | 按时间追加的 JSON Lines，每行一条摘要 |
| `compress_lock:{session_id}` | String | 每次尝试新生成的 UUID，仅在压缩期间存在 |

沿用原有消息与摘要格式，无需迁移历史数据。锁与消息使用不同的过期时间。参数均为整数，在进程初始化时读取。

| 环境变量 | 默认值 | 含义 |
| --- | ---: | --- |
| `SHORT_TERM_MEMORY_TTL` | 3600 | 工作记忆和摘要的有效期，单位为秒 |
| `SHORT_TERM_COMPRESS_LOCK_TTL_MS` | 30000 | 每次获取或续期后的锁有效期，单位为毫秒 |
| `SHORT_TERM_COMPRESS_RENEW_INTERVAL_MS` | 10000 | Watchdog 续期间隔，单位为毫秒，必须大于零且小于锁有效期 |
| `SHORT_TERM_COMPRESS_TIMEOUT_SECONDS` | 120 | 持锁压缩的超时上限，单位为秒，超时后开始取消和清理 |

Redis 模式要求支持 Lua、事务 Pipeline 以及脚本使用的命令。所有写入方需一起升级。旧进程仍可绕开锁执行固定裁剪，部署时应先排空旧任务。

## 调用链

`SwarmCoordinator` 将同一个 `ShortTermMemory` 传给各 Worker。`supervisor_graph.py` 记录主会话，`agent_subgraph.py` 记录子会话。单 Agent 的最终回答也经过异步 `add_message`。`chat_service.py` 在续聊前调用 `restore_session`，从 SQLite 按时间正序回填。若历史查询先创建了没有 LLM 的单例，协调器初始化时会补入客户端。

```mermaid
flowchart TD
    A[追加用户消息或回答 / 回填空会话] --> B[Lua 执行 LPUSH 并刷新记忆 TTL]
    B --> C[释放本地写锁，后台检查压缩]
    B --> R[问诊继续，读写无需获取压缩锁]
    C --> D{本地空闲且 SET NX PX 成功}
    D -- 否 --> E[本次跳过]
    D -- 是 --> F[启动 Watchdog]
    F --> G[事务读取锁和 LRANGE 5 -1]
    G --> H[记录原始条数，恢复时间正序]
    H --> I{仍持锁且满足压缩条件}
    I -- 否 --> X[停止后台任务，按 UUID 比较解锁]
    I -- 是 --> J[按需语义去重，LLM 生成摘要]
    J -- 失败或超时 --> X
    J -- 成功 --> K{Lua 校验锁、消息边界、摘要及 TTL}
    K -- 拒绝或返回未知 --> X
    K -- 通过 --> L[追加摘要，动态裁剪，刷新 TTL，释放锁]
    L --> M[回收 Watchdog 和本地标记]
    X --> M
```

1. 同一进程的会话写锁只覆盖本次追加或回填。回填脚本在 Redis 内检查工作记忆是否存在，避免两个 Worker 同时回填。写入完成后用 `asyncio.create_task` 调度检查。已有本地任务时合并触发，不排队。
2. 后台任务执行一次 `SET compress_lock:{session_id} <uuid> NX PX 30000`。获取失败直接结束，其他会话可同时运行。通过同一事务读取 `GET lock` 和 `LRANGE wm 5 -1`，确保快照来自当前持锁的会话。截取的原始条数是 `len(raw)`，不另外读长度推算。
3. 将右端历史恢复为时间正序。待压缩条数大于 20、平均长度大于 500 字符、语义重复率大于 15% 三者满足任意一个即触发。只有一条历史时也判断长度。重复率按余弦相似度大于 0.9 的消息对占比计算。重复率大于 10% 时，复用本批相似度矩阵按原顺序贪心去重。
4. 使用原有的 `memory/compression_system.j2` 和 `memory/compression_user.j2`。新摘要行保持 `{"role":"assistant","content":"[语义摘要] …"}` 的结构。缺少 LLM、没有可摘要的对话、模型异常或输出为空时，Redis 路径放弃提交。内存模式保留原有截断策略。
5. 普通读取以 `pipeline(transaction=True)` 一次获取工作记忆和摘要。读者看到提交前或提交后的完整状态。返回顺序仍为旧摘要、新摘要、按时间正序的工作记忆。异步入口将同步 Redis I/O 和向量计算交给工作线程。

## 并发写入时如何确定裁剪范围

假设初始有 M1 至 M26。本次 `LRANGE` 覆盖 M1 至 M21，M22 至 M26 保留原文。即使去重后只有 17 条交给 LLM，提交时的 `compressed_count` 仍是 21。并发写入只向左端追加，因此右端的 21 条仍是本批原文。

| 压缩期间新增 | Lua 执行时 LLEN | 保留条数 | 实际命令 | 剩余原文 |
| ---: | ---: | ---: | --- | --- |
| 0 | 26 | 5 | `LTRIM wm 0 4` | M22 至 M26 |
| 2 | 28 | 7 | `LTRIM wm 0 6` | M22 至 M28 |
| 10 | 36 | 15 | `LTRIM wm 0 14` | M22 至 M36 |

`_COMPRESS_LUA` 先校验锁 UUID 和键类型，再计算 `keep_count = LLEN(wm) - compressed_count`。它检查保留窗口、批次首尾两条原始 JSON、TTL、摘要角色、格式和非空内容。全部通过后才读取旧摘要，按换行拼接并依次执行 `SETEX`、`LTRIM`、`EXPIRE`、`DEL`。Redis 运行脚本期间不会插入其他客户端命令，运行时错误也不会自动回滚已完成的命令，因此必须在首次写入前完成校验。

| 脚本返回值 | 含义 |
| --- | --- |
| `SUCCESS` | 摘要、裁剪、TTL 和释放锁均已完成 |
| `LOCK_LOST` | 锁已过期、被撤销或已由其他任务持有 |
| `SESSION_NOT_FOUND` / `SESSION_CHANGED` | 工作记忆不存在，或本批历史的首尾已变化 |
| `INVALID_MESSAGE_COUNT` | 条数非法或会侵入近期保留窗口 |
| `INVALID_KEY_TYPE` / `INVALID_TTL` / `INVALID_SUMMARY` | 数据类型、有效期或摘要校验失败 |

## 锁生命周期与异常处理

- **续期**。Watchdog 每隔 10 秒用 Lua 比较 UUID，一致才 `PEXPIRE`。失锁或续期请求异常会终止等待中的摘要任务。提交脚本再次比较 UUID，旧任务即使迟到也没有写回权限。
- **取消和关闭**。超时、取消、低熵或异常均经过清理路径。若线程中的加锁命令尚未返回，先等待其完成，再比较 UUID 释放。FastAPI 关闭时取消并等待后台压缩任务。无法确认解锁结果时依靠锁 TTL 回收。已发出的同步 I/O 或外部模型请求可能继续执行。
- **提交结果未知**。脚本响应丢失时，服务器可能已经完成提交。客户端只尝试比较解锁，绝不重放追加或裁剪。后续新消息可以再次触发检查。没有普通命令拼接的写回降级路径。
- **清空与重建**。`clear_session` 在一段 Lua 中清理消息、摘要并撤销旧持有者。工作记忆已过期且首次追加或回填时，同样清理遗留摘要和锁。即使重建出完全相同的历史，旧 UUID 也无法提交。删除 API 在 SQLite 归属校验与删除成功后执行 Redis 清理，未初始化的 Worker 也可直接清理。两个存储之间没有跨库事务，Redis 不可用时删除审计会记录 `partial`，需要核查残留缓存。
- **隐私**。后台任务使用独立上下文，避免请求 Trace 收集摘要或模型异常。压缩日志只记录计数、预定义状态和异常类型，不记录原文、摘要、凭证和 UUID。

## 适用边界与验证

动态裁剪要求历史消息仅通过上述入口变更。首尾检查无法发现外部工具直接改写列表中间元素。锁过期后另一个实例可能再次发起模型计算，最终写回仍需要持有有效锁。方案不提供跨节点故障转移的一致性保证。长会话的余弦相似度矩阵占用随消息数平方增长，摘要串也会随轮数增长。

```bash
uv run pytest tests/test_memory/test_short_term_redis.py
uv run pytest --run-integration tests/test_memory/test_redis_compression_integration.py
```

第二条命令使用 PATH 中的 `redis-server`，也可通过 `REDIS_SERVER_BINARY` 指定可执行文件。缺失时会跳过集成测试。测试仅启动关闭 TCP 和持久化的临时 Unix socket 实例，每个用例使用独立会话键，结束时关闭进程。Embedding 和 LLM 均由测试替身提供。

相关代码见 [短期记忆](../mediZJ/memory/short_term.py)、[Lua 脚本](../mediZJ/memory/redis_scripts.py) 和 [熵管理](../mediZJ/memory/entropy_manager.py)。
