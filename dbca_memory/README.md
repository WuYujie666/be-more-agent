# DBCA｜电脑端分层记忆库

[汇报提纲与实测数据](reports/brief.md) · [六表建库 SQL](database/mem0_layers.sql) · [实验入口](benchmark/pipeline.py)

研究问题是，在检索到相同情景记忆时，补充当前事实和原始对话能否改善回答？数据库如何同时保留旧状态、标记当前值并追溯证据？

## 运行边界

| 目录 | 职责 |
| --- | --- |
| `dbca_memory/` | 电脑上的全部课设实验，包括提取、检索、评分、数据库性能与一致性测试 |
| 根目录的 [memory_backend.py](../memory_backend.py)、[memory_providers.py](../memory_providers.py)、[start_agent.sh](../start_agent.sh) | 树莓派机器人的实时记忆服务与启动流程，沿用根目录依赖 |
| `runtime/longmemeval/` | 电脑实验数据和缓存，本地生成，不提交 |
| `runtime/memory/` | 树莓派用户记忆，独立于课设数据 |

电脑端使用[独立的 Mem0 配置](retrieval/store.py)，不加载机器人提示词、实时时钟或备用模型。树莓派无需安装课设依赖。当前没有在树莓派上运行分层评测。

## 数据流

```mermaid
flowchart LR
  A[单次会话和历史日期] --> B[L1 原始消息]
  A --> C[一次模型提取]
  C --> D[L2 情景记忆]
  C --> E[结构化事实候选]
  D --> F[Mem0 和 Qdrant 混合检索]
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
3. [共享检索](retrieval/shared_mem0.py)用 Mem0 的 `infer=False` 写入已提取的 L2。各组共享 BGE 中文向量、Jieba 分词和 BM25 检索结果。默认取前 10 条，阈值 0.1，长度对照组可从同阈值的前 40 条扩充。
4. [分层构建](benchmark/compare_mem0_layers.py)按时间写入[事实](core/facts.py)与[证据关联](core/mem0_layers.py)。正式关系库为 `relations.sqlite3`。模型给出属性及是否单值，SQLite 维护当前值和证据。
5. [回答](benchmark/mem0_reader.py)和[裁判](benchmark/mem0_judge.py)逐题运行。裁判脚本校验哈希后只读取官方模板。可选的[原生 Mem0](benchmark/native_mem0_eval.py)按用户逐段写入，使用历史日期。[原文 RAG](benchmark/raw_rag_eval.py)默认按问答对建索引。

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

以下命令会在缓存未命中时调用模型。示例使用已登录的 AGY CLI。使用 OpenAI 兼容接口时改为 `--backend openai`，在本机环境或未提交的 `.env` 配置 `CLOUD_LLM_BASE_URL`、`CLOUD_LLM_API_KEY`、`CLOUD_LLM_MODEL` 和独立的 `CLOUD_JUDGE_MODEL`。

```powershell
$env:DBCA_RUN = 'pilot_causal'
python -m dbca_memory.benchmark.pipeline --backend agy --cases 830ce83f 1903aded
python -m dbca_memory.benchmark.pipeline --backend agy --cases 830ce83f 1903aded --l3-policy single_only
python -m dbca_memory.benchmark.pipeline --backend agy --cases 830ce83f 1903aded --with-native --with-raw-rag
python -m dbca_memory.benchmark.db_perf_bench --repeats 50
```

- 默认评估五组共享 L2 的消融。Native Mem0 支持 `agy` 和 `openai`。L3 策略可选 `causal`、`single_only` 或 `none`。
- 显式传入 `--cases` 优先。省略时，运行名以 `low30` 开头会使用[固定 30 题](benchmark/low30.json)，否则使用 7 道开发题。请使用新运行名，保留旧目录 `medium7` 和 `low30`。
- `--workers` 和 `--max-llm-concurrency` 默认 8，`--native-workers` 默认 2。上限在单个进程内生效。同一用户的 Native Mem0 按会话顺序写入。避免多个进程同时写同一运行目录。
- [请求缓存](benchmark/llm_runner.py)仅复用完整请求指纹匹配且校验通过的结果。全局缓存为 `runtime/longmemeval/_llm_cache/`。已有数据库缺少可验证指纹时会保留旧文件并新建索引，可能需要重新调用模型。
- 短期限流会退避重试。额度明确耗尽时停止发起新请求。恢复额度后用相同运行名和参数重跑，未完成的 Native Mem0 用户库从头按时间回放，匹配的模型响应可复用。

## 结果与增量重跑

在 `runtime/longmemeval/<运行名>/` 下查看 `pipeline_state.json`。成功后 `shared_mem0/latest_ablation.txt` 指向最近的分层实验目录，其中包含关系库、检索快照和模型输入。进入对应的 `reader_*/` 查看 `summary.md`、`metrics.json` 和 `pipeline_report.json`。性能脚本默认读取最近的分层目录并写入 `db_perf_report.json`。

| 改动 | 可复用的部分 |
| --- | --- |
| L3 策略 | 会话提取、向量索引、L2 检索 |
| 检索阈值、Top-K | 会话提取、向量索引 |
| 回答提示词 | 记忆库和检索上下文 |
| 裁判模型、参考答案 | 已生成的回答 |

历史整批提取、跨会话二次整理、缺失时复制旧事实、用无关条目补足候选池等路径已移除。正式实验需保存运行名、题号、模型、配置和裁判版本。
