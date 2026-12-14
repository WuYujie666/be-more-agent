# DBCA｜电脑端分层记忆库

[100 题对照分析](reports/longmemeval100.md) · [汇报提纲与实测数据](reports/brief.md) · [六表建库 SQL](database/mem0_layers.sql) · [实验入口](benchmark/pipeline.py)

研究问题是，在检索到相同情景记忆时，补充当前事实和原始对话能否改善回答？数据库如何同时保留旧状态、标记当前值并追溯证据？

## 运行边界

| 目录 | 职责 |
| --- | --- |
| `dbca_memory/` | 电脑上的全部课设实验，包括提取、检索、评分、数据库性能与一致性测试 |
| 根目录的 [memory_backend.py](../memory_backend.py)、[memory_providers.py](../memory_providers.py)、[start_agent.sh](../start_agent.sh) | 树莓派机器人的实时记忆服务与启动流程，沿用根目录依赖 |
| `runtime/longmemeval/` | 电脑实验数据和缓存，本地生成，不提交 |
| `runtime/memory/` | 树莓派用户记忆，独立于课设数据 |

电脑端的原生 Mem0 与原文 RAG 对照组使用[独立的 Mem0 配置](retrieval/store.py)，不加载机器人提示词、实时时钟或备用模型。树莓派无需安装课设依赖。当前没有在树莓派上运行分层评测。

## 数据流

```mermaid
flowchart LR
  A[单次会话和历史日期] --> B[L1 原始消息]
  A --> C[一次模型提取]
  C --> D[L2 情景记忆]
  C --> E[结构化事实候选]
  D --> F[SQLite FTS5 与 NumPy 余弦混合检索]
  E --> G[L3 事实版本]
  G -.证据.-> D
  D -.来源.-> B
  F --> H[按实验组组装上下文]
  B --> H
  G --> H
  H --> I[回答与独立评分]
```

1. [数据准备](benchmark/prepare_longmemeval_zh.py)校验固定版本的[中文 LongMemEval-S](https://huggingface.co/datasets/justis-xu/memory-eval-zh/tree/e209267490c686980b29c1bd9571a01edcde1877/longmemeval-s)，把历史和参考答案分库存储。每道题使用独立用户空间。
2. [提取](benchmark/layer_pilot.py)每次只读一段会话，同时产出 L2 和 L3 候选。[对齐](benchmark/alignment.py)只在该段内匹配发言，记录拒绝项和位置修正。词面重叠无法证明事实正确。`memory_v2.sqlite3` 是[三表中间库](database/alignment.sql)。
3. [共享检索](retrieval/sqlite_index.py)按用户写入 L2 正文和 512 维 BGE 向量，使用 Jieba 分词和 SQLite FTS5 建立全文索引。[混合排序](retrieval/sqlite_hybrid.py)先按用户选取向量，用 NumPy 计算精确余弦相似度，再用 FTS5 BM25 分数加权，沿用 Mem0 归一化和排序函数，不启用实体加分。默认前 10 条，阈值 0.1，长度对照组从前 40 条扩充。五组共享检索结果。
4. [分层构建](benchmark/compare_mem0_layers.py)将 L2 索引复制到最终的 `relations.sqlite3`，按时间写入[事实](core/facts.py)与[证据关联](core/mem0_layers.py)。文件内包含六张关系表、正文向量表 `docs` 和 FTS5 虚拟表 `terms`。通过 `episodes.user_id = docs.user_id AND episodes.memory_id = docs.mid` 连接。该文件是独立的只读实验快照。修改输入后由流水线重建，运行目录另有可复用的中间文件。
5. [回答](benchmark/mem0_reader.py)和[裁判](benchmark/mem0_judge.py)逐题运行。裁判脚本校验哈希后只读取官方模板。可选的[原生 Mem0](benchmark/native_mem0_eval.py)按用户逐段写入，使用历史日期。[原文 RAG](benchmark/raw_rag_eval.py)默认按问答对建索引。两个外部对照组继续使用 Qdrant，只有同一批 SQLite 分层消融可以直接归因于上下文组织差异。

## 快速验证

以下命令均从仓库根目录运行。Python 3.11 以上可先运行标准库测试，无需数据、模型或密钥。

```powershell
python -B -m unittest discover -s dbca_memory/tests
```

完整实验使用 Linux 或 Windows + WSL。Windows 从 PowerShell 运行主程序，向量相关步骤调用仓库下的 WSL 虚拟环境。若使用 OpenAI 兼容接口，Windows 主环境也需安装 OpenAI SDK。

```powershell
wsl.exe -e python3 -m venv .venv-wsl
wsl.exe -e .venv-wsl/bin/python -m pip install -r dbca_memory/requirements.txt
wsl.exe -e .venv-wsl/bin/python -m dbca_memory.retrieval.zh_keywords
wsl.exe -e .venv-wsl/bin/python -m dbca_memory.tests.check_mem0_layers
python -m dbca_memory.benchmark.prepare_longmemeval_zh
```

前两项集成检查使用合成数据和固定的模型回复，首次运行需要下载向量模型与 BM25 资源。Linux 可直接在已安装[课设依赖](requirements.txt)的环境里运行各 Python 模块。无需安装树莓派的语音依赖。

## 运行实验

以下命令会在缓存未命中时调用模型。示例使用千问按量付费配置，需先准备下文说明的本地密钥文件。使用 OpenAI 兼容接口时改为 `--backend openai`，在本机环境或未提交的 `.env` 配置 `CLOUD_LLM_BASE_URL`、`CLOUD_LLM_API_KEY`、`CLOUD_LLM_MODEL` 和独立的 `CLOUD_JUDGE_MODEL`。

```powershell
$env:DBCA_QWEN = '1'
$env:DBCA_RUN = 'sqlite_pilot'
python -m dbca_memory.benchmark.pipeline --backend openai --cases 830ce83f 1903aded
python -m dbca_memory.benchmark.pipeline --backend openai --cases 830ce83f 1903aded --l3-policy single_only
python -m dbca_memory.benchmark.pipeline --backend openai --cases 830ce83f 1903aded --with-native
python -m dbca_memory.benchmark.db_perf_bench --repeats 50
```

- 默认评估五组共享 L2 的消融。Native Mem0 支持 `agy`、`acp` 和 `openai`。L3 策略可选 `causal`、`single_only` 或 `none`。
- 显式传入 `--cases` 优先。省略时，运行名以 `low30` 开头会使用[固定 30 题](benchmark/low30.json)，否则使用 7 道开发题。请使用新运行名，保留旧目录 `medium7` 和 `low30`。
- 千问模式默认并行提取 32 段会话，回答用 16 个线程，裁判用 32 个线程。开启 `--with-native` 后，Mem0 默认同时处理 16 个用户（可用 `--native-workers 8` 调回先前配置），每个用户内部仍按时间顺序写入。其他模式默认提取 8 段、Mem0 同时处理 2 个用户。
- `--workers` 同时覆盖提取、回答和裁判的线程数。优先使用各阶段显式传入的 `--reader-workers` 和 `--judge-workers`。`--native-workers` 单独控制 Mem0 用户数。每进程模型请求上限依次取 `--max-llm-concurrency`、`DBCA_LLM_CONCURRENCY`、默认值（千问 32，其他 8）。每个进程按接口与密钥复用 HTTP 连接池。避免多个进程同时写同一运行目录。
- [请求缓存](benchmark/llm_runner.py)仅复用完整请求指纹匹配且校验通过的结果。全局缓存为 `runtime/longmemeval/_llm_cache/`。已有数据库缺少可验证指纹时会保留旧文件并新建索引，可能需要重新调用模型。
- 短期限流会退避重试。额度明确耗尽时停止发起新请求。恢复额度后用相同运行名和参数重跑，未完成的 Native Mem0 用户库从头按时间回放，匹配的模型响应可复用。

### 千问按量付费与本地进程池

千问模式只读取本机 `dbca_memory/qwenAPI.txt` 中的单行密钥，固定访问[千问 AI 平台按量付费接口](https://platform.qianwenai.com/docs/developer-guides/clients-and-developer-tools/workbuddy)。该文件已加入 Git 忽略列表。提取和答题默认用 `qwen3.7-flash`，裁判默认用 `qwen3.8-flash`。千问模式下所有阶段（含原生 Mem0）均传入 `enable_thinking=false`，旧版未指定思考模式的请求不会命中此缓存。下面的单题实验会处理该题的全部历史会话并产生费用。

```powershell
$env:DBCA_QWEN = '1'
$env:DBCA_RUN = 'qwen37_pilot'
python -m dbca_memory.benchmark.pipeline --backend openai --cases 830ce83f --with-native
```

`DBCA_QWEN=1` 时流水线默认选择 OpenAI 兼容接口。切换供应商前清除该环境变量。Windows 和 WSL 读取同一份本地文件。

实验性 `--backend acp` 通过 AGY 调用 Gemini，仅在已登录且服务可用时使用。每个 Python 进程按需启动工作进程，上限由 `--max-llm-concurrency` 控制。每次请求新建会话，单个进程最多处理 64 个会话，协议错误或超时后丢弃进程。模型 ID 后缀须与推理强度一致，默认 low。ACP 用提示词描述 JSON Schema 并在本地校验，与单次 `agy` 的缓存分开。尚未验证真实长会话吞吐量。

## 结果与增量重跑

`shared_mem0` 沿用历史目录名。SQLite 索引与旧 Qdrant 索引分开缓存，迁移不需要删除旧运行。新流程首次运行会重新建索引，变化的上下文可能触发新的回答和评分。

加 `--scores-only` 可照常调用裁判，保留 `judge_*/scores.json` 中的逐题判定，跳过准确率汇总和 `summary.md`、`metrics.json` 生成。用 `pipeline_report.json` 的 `missing_by_mode` 查看每组缺少的题号，`complete` 表示逐题判定是否齐全。

提取、Mem0 写入、答题和评分阶段会在常规请求重试后继续处理其他任务，阶段末再重试一次失败项。各阶段目录的 `*_failures.json` 记录失败历史和仍未解决的任务。SQLite 提取缺段时排除对应题目，Mem0 按用户重试并保留会话顺序。缺失结果不填充为错误答案。鉴权或余额异常、连续 10 个任务失败及程序内部异常会停止运行，修复后用相同参数续跑。

千问 3.7/3.8 Flash 提取使用原生严格 JSON Schema。同一运行目录中以前以 JSON Object 生成且通过校验的会话可继续使用，新生成的严格模式结果使用独立缓存键。

在 `runtime/longmemeval/<运行名>/` 下查看 `pipeline_state.json`。成功后 `shared_mem0/latest_ablation.txt` 指向最近的分层实验目录，其中包含关系库、检索快照和模型输入。进入对应的 `reader_*/` 查看 `summary.md`、`metrics.json` 和 `pipeline_report.json`。性能脚本默认读取最近的分层目录并写入 `db_perf_report.json`。

| 改动 | 可复用的部分 |
| --- | --- |
| L3 策略 | 会话提取、向量索引、L2 检索 |
| 检索阈值、Top-K | 会话提取、向量索引 |
| 回答提示词 | 记忆库和检索上下文 |
| 裁判模型、参考答案 | 已生成的回答 |

历史整批提取、跨会话二次整理、缺失时复制旧事实、用无关条目补足候选池等路径已移除。正式实验需保存运行名、题号、模型、配置和裁判版本。

## 历史 Qdrant 索引回放（可选）

在已装课设依赖的 Linux 或 WSL 仓库根目录执行。把最后的路径换成旧版 Qdrant 流程中包含 `retrieval.json` 的共享索引目录，保留对应的 `vecstore-*`、`memory_v2.sqlite3`、本地模型及评测库。

```bash
HF_HUB_OFFLINE=1 MEM0_TELEMETRY=false OPENBLAS_NUM_THREADS=1 .venv-wsl/bin/python -m dbca_memory.benchmark.sqlite_replay runtime/longmemeval/inc_verify2/shared_mem0/index-12291402-7f2cc1b4
```

[回放脚本](benchmark/sqlite_replay.py)将已有 Qdrant 索引复制到临时目录，把同一批 L2 正文和向量导入 [SQLite 检索模块](retrieval/sqlite_hybrid.py)。两组共用离线 BGE 查询向量、Jieba 分词和 Mem0 排序函数，实体加分为空。SQLite 使用 NumPy 精确余弦和 FTS5 自有的 BM25 分数。脚本要求 Qdrant 回放的前 K 条 ID、顺序及正文与快照完全一致。参考证据只在打分时读取。

[两题试验记录](reports/sqlite_replay.json)中，`top_session_turns` 为从零开始的会话及发言编号。每题交替计时 50 次，包含分词、检索、排序与返回正文，不含加载、建库、查询向量生成和回答。磁盘只比较 Qdrant 的 vectors 目录与 SQLite 的 L2 索引文件。样本量不足以判断回答准确率。这组历史回放不代表新版端到端成绩。
