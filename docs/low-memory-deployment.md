# 小内存服务器部署与验收

本文记录单机试用环境。项目原有 Docker 启动方式不变。云端使用系统服务运行一个 Uvicorn 进程，Nginx 提供 HTTPS 和前端静态文件。后端、Redis 分别只监听本机的 8000 和 6379 端口。Redis 单独配置密码、AOF 和 64 MiB 内存上限，短期记忆有效期为一小时。

## 访问边界

浏览器直接显示应用登录页。Nginx 提供 HTTPS 和静态资源，转发请求前清除旧的 Authorization 头。后端要求业务 API 和上传文件请求携带有效的站内会话 Cookie。普通用户登录后进入问诊，管理员默认进入仪表盘。退出会撤销当前会话。在共用设备上退出登录后应关闭浏览窗口。

登录接口只接受服务端配置的账号。Nginx 将登录请求体限制在 8 KiB，每个来源 IP 的持续速率为每分钟 6 次，每个站点每秒 2 次，各允许额外突发 6 次。超过限制时返回 429。应用会话 Cookie 启用 Secure、HttpOnly 和 SameSite=Strict。

对外开放前需先完成适用的备案、用户身份认证和数据合规检查。当前环境只适合个人测试。模型服务和 Mem0 会参与数据处理，验收只使用无个人信息的测试文本。请勿上传真实病历、身份证件或带有身份信息的报告。

## 运行目录

| 用途 | 服务器路径 |
| --- | --- |
| Python 源码、技能和提示词 | `/opt/medicalmind/release` |
| Vue 静态文件 | `/opt/medicalmind/web` |
| Python 环境和带哈希的安装清单 | `/opt/medicalmind/venv`、`/opt/medicalmind/requirements.txt` |
| 推理模型和初始文档 | `/opt/medicalmind/models/bge`、`/opt/medicalmind/seed-documents` |
| 业务数据库、向量库、上传、摘要和日志 | `/var/lib/medicalmind` |
| Redis 数据 | `/var/lib/redis` |
| 仅 root 可读的业务密钥 | `/etc/medicalmind/backend.env` |
| 推理线程数、离线模式和模型路径 | `/etc/medicalmind/runtime.env` |
| Nginx 路由、代理和登录限流 | `/etc/nginx/conf.d/medicalmind-*.conf`、`/etc/nginx/medicalmind-app.inc`、`/etc/nginx/medicalmind-proxy.inc`、`/etc/nginx/conf.d/00-medicalmind-login.conf` |

应用使用独立的 `medicalmind` 系统用户。发布目录下的可写数据路径通过软链接映射到持久化目录。更新时保留这些链接，禁止用本地数据库、患者文件或开发环境的 `.env` 覆盖云端数据。服务器到期前如需保留数据，应先停写并加密备份业务目录、Redis 持久化文件及服务配置。

## 配置和轮换登录账号

在可信终端中进入项目根目录，以实际账号名替换示例名称，按提示输入密码。每次生成时列出全部需要继续使用的账号。

```sh
python3 -m mediZJ.api.passwords member operator
```

将命令生成的 `MEDIZJ_PASSWORD_HASHES` 整行保存到仅 root 可读的 `/etc/medicalmind/backend.env`，替换旧值。设置 `MEDIZJ_ADMIN_USERNAME=operator` 指定唯一管理员，保持 `AUTH_COOKIE_SECURE=true`。文件权限应为 0600。生成器为每个密码使用 16 字节随机盐和 600000 轮 PBKDF2-HMAC-SHA256。禁止将输出放进 Git、网页或部署包。

执行 `sudo systemctl restart medicalmind` 后重新验证两类账号。凭据配置变更会使旧会话失效。移出账号列表会取消登录权限，SQLite 中的用户和历史数据仍保留。首次从旧版升级时，在原有入口保护下先验证新登录、拒绝空密码和越权访问，再移除 Nginx 的 `auth_basic` 与 `auth_basic_user_file` 并重载。确认访问首页无浏览器验证弹窗后清理旧口令文件。

## 复现向量模型

原有默认路径继续使用 SentenceTransformer。仅当模型名为 `BAAI/bge-small-zh-v1.5` 且设置了 `BGE_ONNX_DIR` 时，应用从该目录加载 ONNX 模型与分词器。导出只读取本地快照，保留 CLS 池化和 L2 归一化。导出脚本用中英文、空文本和超长文本对比参考模型，逐元素绝对误差超过 `1e-5` 时停止。

在有完整项目依赖的构建机上，从仓库根目录执行。将 `SNAPSHOT` 设为含 `model.safetensors` 的本地模型快照目录，`OUTPUT` 设为仓库外尚不存在的输出目录。

```sh
HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false uv run --frozen --with onnx python -m scripts.export_bge_onnx "$SNAPSHOT" "$OUTPUT"
```

只传输输出的 `model.onnx` 和 `tokenizer.json`。云端采用 ONNX Runtime CPU、每批最多两条文本和单线程推理，避免加载 PyTorch 及 CUDA 组件。服务器使用 Python 3.11 的独立依赖清单，保留 `onnxruntime` 和 `tokenizers`，并以 Requests 2.34.2 替换锁文件中已撤回的 2.32.0。不要在该小内存实例上直接执行完整的 `uv sync`。

## 维护与验证

在阿里云 Workbench 的 Shell 中执行下列命令。后端根路径用于进程就绪检查。登录后仅管理员能访问 `/api/health` 和 `/api/dashboard/stats`。健康接口的模型和记忆标志只表示配置存在，实际调用需另用不含个人信息的测试请求验证。

```sh
sudo systemctl is-active medicalmind nginx redis medicalmind-certbot.timer
sudo systemctl show medicalmind -p NRestarts -p MemoryCurrent
curl -fsS http://127.0.0.1:8000/
sudo nginx -t
sudo systemctl list-timers medicalmind-certbot.timer
free -h
df -h /
```

修改运行配置后用 `sudo systemctl restart medicalmind` 重启后端。Nginx 修改后先执行 `sudo nginx -t`，通过后再执行 `sudo systemctl reload nginx`。证书由独立 Certbot 环境续期，成功后检查并重载 Nginx。保留 80 端口的 ACME 验证路径。仅在知识库为空时运行初始化服务，避免两个进程同时打开同一个 Milvus Lite 文件。

域名启用前执行 `sudo /usr/local/sbin/medicalmind-domain --check`。只有根域名和 www 的公共 DNS 均已指向本机、且满足网站接入要求时才执行 `sudo /usr/local/sbin/medicalmind-domain --activate`。该命令申请并校验证书，检查 Nginx 配置并沿用站内登录和限流。它不会提交实名认证或备案，也不会更改 DNS。

## 前端资源和群聊回调

生产构建关闭源码映射。Nginx 站点应引入与构建匹配的 `frontend/medicalmind-assets.inc`，确认支持 `auth_request`。登录页依赖的 `p-` 资源可公开取得，`r-` 资源需要有效登录，`o-` 和旧版未分级资源需要管理员身份。匿名访问业务资源应返回 401，普通用户访问后台资源应返回 403。接口文档、源码映射和备份路径应返回 404。已经交付给授权浏览器的脚本仍可能被分析，业务权限与密钥处理必须留在服务端。

QQ 使用 [单群接入及临时问诊流程](qq-bot.md)。后端运行环境需包含与项目锁文件相符的 PyNaCl 及其依赖。恢复轻量服务器时选择匹配 Python 和系统架构的预编译包，核对清单哈希后安装。配置目录随持久化的 `mediZJ/memory/data` 管理，切勿用构建目录覆盖。只让 `/api/qq-bot/webhook` 接收平台回调，由后端验签。管理配置与绑定接口仍须管理员登录。网站启用服务不代表机器人已有入群资格或已开启回复。

该部署运行单个后端工作进程。重启会结束等待中的问卷、清除 QQ 临时上下文。发布前检查连接空闲并保留旧版文件及校验清单。发布后检查 [对话分流及进度](chat-latency.md)，核实机器人的模式、群绑定、密钥存在标志和启用状态没有意外变化。

## 离线评测中心

生产服务维持单进程，后台每次只采集一个用例。独立进程在采集结束后退出，再运行评分器，避免同时占用两套依赖的内存。真实采集会消耗服务的模型额度。不要在有大量问诊请求时启动全量采集。

- 服务读取相同的嵌入模型和相关性阈值。发布时同步仓库内置题集与固定文档到 `mediZJ/eval/data/`、`mediZJ/eval/corpus/`。文档副本不覆盖线上 Milvus 数据目录。
- 评分依赖按 `eval_runtime/uv.lock` 单独安装。具备 uv 的主机可用 `uv sync --project eval_runtime --frozen`。本实例使用匹配 Python 3.11 和 Linux x86_64 的锁定依赖目录 `eval_runtime/vendor/`，评分器以 `-I -S -B` 启动。该目录优先于评分虚拟环境，更新时需同步校验版本和文件摘要。
- 将 `mediZJ/eval/results` 链接到服务用户独占的持久化路径 `/var/lib/medicalmind/evaluations`，或显式设置 `MEDIZJ_EVAL_DIR`。目录权限 0700，文件 0600。确保任务目录、题集版本与预测文件均不在 Nginx 静态根目录下。回滚先保留数据，再恢复代码。
- 切换前以服务账号离线复算一份完整历史快照，核对题目指纹和逐项结果。切换后确认匿名、普通账号和管理员访问 `/api/evaluations` 分别返回 401、403 和 200，检查新后台资源的访问边界，再运行快速验证并核对报告。详见 [离线评测指南](offline-evaluation.md)。
