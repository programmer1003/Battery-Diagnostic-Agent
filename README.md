# Battery Diagnostic Agent

面向新能源汽车动力电池排障的多智能体诊断系统。用户可以直接描述故障或输入故障码，也可以选择上传电池时序数据（CSV）或维修手册（PDF）。
系统按需结合 TF-GDC 时序异常检测与手册检索，生成带来源标注、经过安全审核的诊断方案。

例如，直接问「P3001 是什么意思？」即可查询内置示例手册；要分析自己的电池记录时，再在同一对话上传 CSV。示例手册不对应特定量产车型，系统输出不替代实车检测。

[系统架构](#架构) · [本地运行](#运行) · [开始问诊](#开始问诊) · [评测结果](#评测结果) · [监控与轨迹示例](docs/observability_validation.md)

![电池诊断系统界面](docs/demo.png)

## 架构

```
用户问题 → Planner ─┬─ direct   寒暄等简单问题，Planner 直接回复
                    ├─ clarify  信息不足，先向用户追问（问数据但未上传 CSV 时提示上传）
                    └─ full     按复杂度分配补充检索预算（常规 1 次 / 复杂 2 次）
                          ↓
          ┌─ Data Analyst  TF-GDC 异常分数 + 手册阈值规则 → 候选故障条目
          ├─ Retrieval     Query Rewrite → BM25(jieba) + Chroma(bge-m3) → BGE-Reranker → 证据门限
          └─ Safety        问题关键词 / 条目风险等级 / 数据结论 → 必须引用的安全条目
                          ↓
                    Diagnosis（只读结构化证据，逐条标注来源）── 证据不足 → Retrieval 补充检索
                          ↓
                    Reviewer ─┬─ PASS             → Final Response
                              ├─ REJECT 缺证据    → Retrieval 补充检索 → Diagnosis
                              └─ REJECT 其他问题  → Diagnosis（最多重试 2 次，仍缺安全条目则强制前置）
```

| Agent | 职责 | LLM |
|---|---|---|
| Planner | 选择 direct / clarify / full 路由并判断复杂度；决定时序分析、检索、安全评估和检索词。缺数据时提示上传，风险问题仍走安全流程 | 是 |
| Data Analyst | TF-GDC 滑动窗口局部分数 + 欠压/过压/过温/低温/快速温升/传感器故障规则 | 否 |
| Retrieval | 双路混合检索、交叉编码器重排、低于阈值返回"无证据"；数据给出的条目强制召回 | 否 |
| Safety | 高压、热失控、碰撞、泡水、触电五类风险规则，输出风险等级和 S01–S06 条目 | 否 |
| Diagnosis | 依据证据生成方案，每个结论后写 `（来源：条目编号）` | 是 |
| Reviewer | 先跑规则（编造故障码、缺来源标注、缺安全条目、无证据未拒答），通过后再做 LLM 审核；驳回时可给出 `missing_evidence`，把请求交回 Retrieval | 是 |

**记忆分层**（[docs/memory_design.md](docs/memory_design.md)）

| 存储 | 内容 | 生命周期 |
|---|---|---|
| LangGraph PostgresSaver | 每个 `thread_id` 的图状态 | 持久，重启可恢复 |
| Redis | 最近对话窗口、上传数据、会话锁、限流计数 | TTL |
| PostgreSQL | 完整消息、带风险等级的诊断记录、会话重建信息 | 持久（长期记忆） |
| Chroma | 手册向量，按内容哈希复用 | 持久，不存用户数据 |

**工程约束**
- 无降级：Redis、PostgreSQL、Checkpointer、TF-GDC、嵌入模型、Reranker、LLM 任一不可用则启动失败，运行时存储出错返回 503。
- 会话隔离：`thread_id = {调用方}:{conversation_id}`；同一会话的并发请求由 Redis 锁串行化，冲突返回 409。
- 图执行保护：`recursion_limit`、审核重试上限、补充检索预算（Diagnosis 和 Reviewer 共用）、每轮开始重置上轮证据与计数。
- 接口保护：`X-API-Key` 鉴权、Redis 按 key 每分钟限流（429 + `Retry-After`）、上传大小与行数限制、会话归属校验。
- 流式：`/diagnose_stream` 按 Agent 推送状态事件，审核通过后再推送正文。

## 评测结果

知识库是 45 条自写的演示维修手册（按公开标准和通用原理起草）。以下历史指标针对原评测流程，不能直接当作免上传入口的成绩。见[新旧入口对照与三轮验收](docs/optional_session_validation.md)。

**独立测试集**：37 题，`evals/test_set.jsonl`。题目由 Qwen 仅依据手册条目生成，经自动校验和人工审核后冻结，只跑一次用于报告。
生成模型 deepseek-chat，Ragas 裁判 qwen-plus。

| RAG 指标 | 值 | Agent 指标 | 值 |
|---|---|---|---|
| Context Recall | 0.984 | 安全条目召回（15 道高风险题） | 1.0 |
| Faithfulness | 0.895 | Reviewer 拦截率（65 份错误初稿） | 1.0 |
| 故障码命中率 | 1.0 | Reviewer 误拒率（15 份正确初稿） | 0.067 |
| 不可回答题拒答 | 4/4 | Planner 路由三项全对 | 0.838 |
| 可回答题误拒 | 0 | 审核重试 | 1/37 |

| 系统指标 | 值 |
|---|---|
| 图执行延迟 p50 / p95 / p99 | 8.3 / 11.2 / 11.7 s |
| SSE 首个状态事件 p50 | 0.88 s |
| 单题 token / 成本上限 | 3127 / 0.0068 元 |
| 吞吐（LLM 替换为 0.5 s 桩，CPU） | 约 0.5 req/s，瓶颈为检索 |
| 会话锁：同会话 6 并发 | 2×200，4×409，无 5xx |
| 限流 30 次/分钟：40 并发突发 | 放行 30，13×429 |

**开发集上的迭代过程**（40 题，裁判 deepseek-chat）

| 版本 | Context Recall | Faithfulness | p50 延迟 |
|---|---|---|---|
| A 单 Agent，MiniLM + 300 字切块 | 0.426 | 0.402 | 9.6 s |
| B 换 bge-m3 | 0.773 | 0.602 | 6.8 s |
| C 按手册条目切块 | 0.947 | 0.657 | 7.5 s |
| D 证据门限、故障码直达、jieba BM25 | 0.974 | 0.784 | 6.5 s |
| E 多智能体 + PostgresSaver | 1.000 | 0.955 | 6.6 s |

同一批开发集回答换 Qwen 重新打分，Faithfulness 为 0.944，与 DeepSeek 自评相差 0.01。

**Agent 回调与 Planner 路由**（在版本 E 之后加入，只在开发题上测过）

上面的独立测试集结果是在这两项加入之前测的，测试集已冻结，没有重跑。

Agent 回调：10 道需要多个条目的组合题，回调关闭 → 开启（另有 3 道对照题结果不变）。

| 指标 | 关闭 | 开启 |
|---|---|---|
| 所需条目全部到达 Diagnosis | 1/10 | 6/10 |
| 所需条目被引用（平均） | 0.683 | 0.900 |
| 每题驳回次数 | 1.3 | 0.5 |
| 单题 token | 8092 | 6668 |
| 图执行延迟 p50 | 10.06 s | 8.69 s |

Planner 路由：26 道路由题（8 道模糊题、4 道寒暄、14 道具体题或风险题）。路由准确率 26/26，
该追问的 8/8 都追问，其余 18 道误追问 0 次；4 道描述模糊的风险题全部进入安全流程。

| 题组 | 单题 token（关闭 → 开启） | 图执行延迟 p50 |
|---|---|---|
| 模糊题（8） | 1511 → 517（−66%） | 2.32 → 0.82 s |
| 寒暄（4） | 826 → 506（−39%） | 1.26 → 0.63 s |
| 全部（26） | 2131 → 1741（−18%） | 5.24 → 3.66 s |

开启路由后在 40 题开发集上回归（Qwen 裁判）：Context Recall 1.0、Faithfulness 0.954（版本 E 为 1.0 / 0.944），
40 题全部走 full 路由，10 道安全题的安全条目召回不变；单题 token 3433 → 3712，p50 6.61 → 5.87 s。

详细结果：[phase3_test_set.md](evals/results/phase3_test_set.md)、[retrieval_ablation.md](evals/results/retrieval_ablation.md)、
[multi_agent_vs_single.md](evals/results/multi_agent_vs_single.md)、[data_analyst_eval.md](evals/results/data_analyst_eval.md)、
[tfgdc_ablation.md](evals/results/tfgdc_ablation.md)、[callback_ablation.md](evals/results/callback_ablation.md)、
[planner_routing.md](evals/results/planner_routing.md)、[loadtest/RESULTS.md](loadtest/RESULTS.md)。

**已知局限**
- 手册和测试题审核都由项目作者完成，测试集是独立留出集，不是外部基准。
- TF-GDC 在本项目中只用合成数据评估：180 个合成样例上，规则 + TF-GDC 的 F1 为 0.885，只用规则为 0.667；
  对比滚动中位数和 z-score 基线，正常数据误报从 38/60、57/60 降到 11/60。电压平台卡死 0/10 未检出，
  缓慢放电漂移 8/10 误报。未在公开电池数据集上重新评估。
- 回调和路由的题目由作者编写，规模小（13 题、26 题），每种配置只跑一次。
- 误追问为 0 有一部分来自规则拦截（风险词、故障码、数据问题禁止追问），不完全是模型判断。
- 真实模型上补充检索全部由 Reviewer 发起，Diagnosis 主动请求补充检索的路径只有单元测试覆盖。
- 检索在 CPU 上运行，单机吞吐约 0.5 req/s；正文要等审核通过才推送，首个正文 token 约 7.6 s。

## 运行

**Docker**（需要 Docker Desktop）

模型文件不打进镜像，运行时挂载。准备一个目录，包含 `bge-m3/`、`hf_cache/`（含 `BAAI/bge-reranker-base`）和 `best_model.pth`：

```bash
cp .env.example .env        # 配置模型与业务密钥；Compose 还需设置随机的 POSTGRES_PASSWORD（仅用字母和数字）
MODELS_DIR=/path/to/models docker compose up --build
# 后端 http://localhost:8000/docs   前端 http://localhost:8501
```

**本地**（Python 3.12，需要本机 PostgreSQL 和 Redis）

先从 `.env.example` 创建 `.env`，填写实际 `DATABASE_URL`、`REDIS_URL`、模型路径和 API 密钥。数据库地址不内置于代码。

```bash
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-docker.txt
python api_main.py                  # 等 /health 返回 200
streamlit run main.py
```

### 开始问诊

诊断页默认为 `http://127.0.0.1:8501`。如 API 使用其他端口（例如本机的 `18080`），启动两个 Streamlit 页面时设置 `API_BASE_URL=http://127.0.0.1:18080`。业务请求均需 `X-API-Key`，页面由服务端代为携带。

|资料|页面操作|API 调用顺序|
|---|---|---|
|无需文件|直接输入问题|`POST /sessions`，无请求体，返回 `session_id`|
|仅 CSV|选择电芯体系并上传，随后提问|`POST /upload_csv`，用返回的 `session_id` 作为表单字段调用 `/sessions`|
|仅 PDF|上传后点击“使用这份手册”|`POST /build_agent`，只传 `file`，返回 `session_id`|
|CSV 和 PDF|先上传数据，再启用自定义手册|保留 `/upload_csv` → `/build_agent` 原有流程|

以上流程完成后，均向 `POST /diagnose` 或 `/diagnose_stream` 发送 JSON：`query`、`session_id` 和可选的 `conversation_id`。同一对话保持 ID 不变。`/sessions` 对已有手册只复用，不覆盖。内置资料是 `Battery_RAG/battery_manual_full.txt`，按条目切成前言和 45 条示例，代码和阈值不代表真实车型。未上传 CSV 不能得出实测诊断。内置资料不可用时返回 503，不会绕开检索和审核。

可在原会话用 `/upload_csv` 补传 `file` 和 `session_id`，再次提出数据分析问题。数据默认保留一小时，以 `ttl_seconds` 为准，过期可重新上传。首次补传保留对话；页面更换手册、CSV 内容或电芯体系时开启新对话。外部 API 客户端替换资料时也应更换 `conversation_id`。单独移除上传控件中的文件不撤回已经提交的资料。

“新对话”保留资料，清空页面聊天并更换对话编号。“清空资料并重新开始”同时解除页面与当前会话的关联，下一次提问重新创建会话。两者都不会删除数据库中的历史记录。

### 运行监控（本机管理员）

在 `.env` 新增 `MONITOR_ADMIN_KEY`，使用至少 24 位独立随机 ASCII 字符串，不要复用业务或模型密钥。
重启 API 后访问 `http://127.0.0.1:8502`，用该密钥登录。没有配置时监控接口拒绝访问，普通诊断仍可用。

```bash
streamlit run admin_dashboard.py --server.address 127.0.0.1 --server.port 8502
```

- 每次请求均返回 `X-Request-ID`，不改变 `session_id`、`thread_id` 或 SSE 首事件。
  先按编号查请求轨迹，再按节点顺序查看跳过、驳回、补检与耗时。诊断流内的 `error` 即使 HTTP 200 也计为失败。
- 只读接口：`GET /monitor/summary`、`GET /monitor/runs`、`GET /monitor/runs/{request_id}`，使用 `X-Monitor-Key` 请求头。
  列表支持 `hours`、`status`、`risk`、`agent`、`error_code`、`limit`、`offset`。列表含创建会话、上传和构建，概览仅统计诊断。
- 服务启动时检查并创建独立的 `diagnosis_runs`、`agent_spans` 表（首次需要建表权限）。后台线程按请求写入，
  不写聊天表和 checkpoint 表。写入失败或队列满会告警并计数；轨迹不是可靠审计账本。`TRACE_RETENTION_DAYS=0`
  默认保留全部；设为正整数后启动时及每小时清理过期请求和关联节点，每批 500 条，满批一分钟后继续。
- `GET /monitor/errors` 按 `module`、`error_code`、`hours`、`limit`、`offset` 查询本机最近 4 MiB 的错误日志，
  不返回原始行。请求轨迹可按编号查看节点时间轴。平均重试只统计成功请求中审核驳回后重新执行诊断的次数。
- Windows 应用日志默认在 `D:/project/soft/logs/battery-agent/`，其他平台为 `./logs/`。`app.jsonl`、`error.jsonl`
  按大小轮转。单进程运行；多进程需分别设置 `LOG_DIR` 或改用集中采集。业务日志和轨迹仅记录允许的字段，
  不包含问答正文、检索词或密钥；原有业务记忆和评测结果仍含正文，应另行限制访问。LangSmith 输入、输出默认隐藏。
- P50/P95/P99 为成功请求服务端全程耗时，SSE 包括分块推送。首状态、首段正文为服务端生成事件的时间，
  不等同于客户端接收时间或模型 TTFT。检索按首次/补充分组，排除评测探针；向量耗时含查询编码。无证据比例不等于拒答准确率。
  费用仅在填入 `INPUT_CNY_PER_MILLION` 和 `OUTPUT_CNY_PER_MILLION` 后按已上报用量估算，不是账单。
  详见[监控验收与性能对照](docs/observability_validation.md)。

**测试与评测**

测试使用独立 `REDIS_URL`（旧鉴权测试会清空该库的限流键）和独立 PostgreSQL `TEST_DATABASE_URL`，关闭远程追踪。

```bash
python -m unittest discover -s tests
python evals/make_fixtures.py                         # 生成评测用 CSV 和 PDF
python evals/run_eval.py --dataset evals/golden_dataset.jsonl --label dev_run
python evals/reviewer_intercept.py --dataset evals/test_set.jsonl
python loadtest/stub_llm_server.py & python loadtest/run_load.py --concurrency 4
```

## 目录

```
api_main.py          FastAPI 服务：启动检查、鉴权限流、会话锁、SSE
agents.py            LangGraph 多智能体图
retrieval.py         混合检索与重排      chunking.py   按条目切块
data_analyst.py      TF-GDC + 阈值规则   tf_gdc.py     模型结构
memory_store.py      PostgreSQL + Redis 记忆
main.py              Streamlit 前端
admin_dashboard.py   管理员监控页面
observability/       JSON 日志、请求关联、异常分类、轨迹存储和查询
evals/               开发集、测试集、评测脚本与结果
loadtest/            压测脚本与结果
tests/               单元与集成测试
```
