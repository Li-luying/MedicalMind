# MedicalMind 回归与上线验收

2026-12-27 发布，版本 `42014ebe-4a5ba5a0`。沿用公网 IP 的 HTTPS 入口、站内账号登录和单进程部署。未更换域名、账号、密钥或数据库。服务器保留两次发布前的代码备份。

## 主要修复与复测

| 场景 | 验收方法 | 预期结果 |
| --- | --- | --- |
| 手机问诊 | 在窄屏打开问诊，输入多行中文，切换横竖屏并缩小可视高度 | 输入框、附件和发送按钮可操作，底部导航不遮挡，中文输入法选词时不会误发 |
| 问卷与断连 | 问卷事件和暂停在同一时刻到达，提交过期答案、重复答案，中途关闭连接 | 有效问卷正常展示，旧答案不串入新问卷，释放会话锁和队列 |
| 历史回放 | 客户端收到 `done` 后立即断开，再打开历史 | 结束事件前已执行回放保存，长期记忆评估不会占用会话锁 |
| 会话隔离 | 快速切换会话、退出、重新登录，让旧请求最后返回 | 过期结果不覆盖新账号或新会话，登录过期会返回登录页 |
| 短期记忆 | 压缩期间追加消息、取消任务、删除后复用会话 ID | 仅替换原压缩区间，保留新消息，旧任务不能覆盖新会话 |
| 长期记忆 | 模拟 Mem0 初始化慢、请求失败、结果为空和模型字段缺失 | 首次联网校验在工作线程运行，超时后不再启动尚未发出的写入，单条无效记录不阻塞其他有效记录 |
| 知识库 | 空库检索、无匹配类型、文档更新失败、删除最后一个文档后再查 | 空集合返回空列表，数据库故障仍报错，替换失败时保护原文，重组文档去除重复片段 |
| 报告、档案与后台 | 检查无效测量值、并发取消、病史确认与重复记录、跨页统计 | 校验错误不产生部分确认，取消状态不被晚到的结果覆盖，统计不受单页条数限制 |
| 服务退出 | 在模型流读取或记忆任务执行中关闭服务 | 先处理后台任务，再关闭模型连接。长期记忆默认留出 5 秒，随后取消未完成任务。已经发出的远程请求可能仍在服务端执行 |

## 验证结果

- 后端分两组运行。663 项本地测试通过，包括独立 Redis 实例和临时 Milvus Lite 数据库。另有 11 项合成案例使用真实模型网关，最后一轮记录到 45 次 HTTP 200，进程正常退出。最后一轮隔离了 Mem0，未做生产长期记忆写入验收。
- 前端 24 个测试文件共 95 项通过。ESLint、Vue 类型检查和生产构建通过。隔离页面的浏览器检查使用合成数据，涵盖用户端、管理端和不同屏幕尺寸。
- 公网验证了 34 个静态文件、11 个页面入口和 11 个未登录接口。登录后普通用户访问 5 个管理接口均返回 403，管理员访问均返回 200。退出后原会话返回 401。
- 在 402 × 690 CSS 像素的公网浏览器视口，单行输入框底边位于 623，底部导航从 634 开始。已检查多行输入和控件命中。未在实体 iPhone 上验证系统键盘。
- Python 检查保留一条来自 `jieba` 的 `pkg_resources` 弃用警告。自动化测试验证软件行为，未评估临床准确性。

## 本地复验

使用独立的源码副本和测试数据目录，排除开发数据、上传文件、生产凭据和日志。部分依赖导入时会从虚拟环境的上级目录查找 `.env`，因此测试虚拟环境也应与生产配置隔离。Redis 测试会启动只监听 Unix socket 的临时进程，可用 `REDIS_SERVER_BINARY` 指定程序。检查测试摘要中的跳过项。

```sh
ruff check mediZJ scripts tests
mypy --ignore-missing-imports --follow-imports=silent mediZJ
python -m pytest --run-integration -W error::ResourceWarning \
  --ignore=tests/test_integration/test_swarm.py \
  --ignore=tests/test_integration/test_harness.py \
  --ignore=tests/test_integration/test_memory.py \
  --deselect=tests/test_integration/test_singletons.py::TestSingletonIntegration::test_no_duplicate_memory_save
cd frontend
npm run lint
npm run typecheck
npm test
npm run build
```

真实模型组需要单独提供获准使用的测试网关配置，会消耗模型额度。在项目根目录执行以下命令，测试只使用仓库内的合成案例。

```sh
python -m pytest tests/test_integration --run-integration -W error::ResourceWarning \
  -k 'not test_short_term_memory_singleton and not test_medical_knowledge_base_singleton and not test_session_db_singleton'
```

## 发布及回退

发布前校验包和线上文件的 SHA-256，在后端连接空闲时备份并更新。若启动或接口校验失败，恢复上一个版本并重新验证服务。此次演练还覆盖了线上代码变动、静态资源不匹配和目标路径含意外符号链接的情况。回退只恢复对应发布涉及的文件，保留数据库和上传目录。日常巡检参见[部署与验收](low-memory-deployment.md)，Redis 并发控制参见[增量压缩说明](redis-short-term-compression.md)。
