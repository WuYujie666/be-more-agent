# 中文 LongMemEval 分层记忆消融实验

[逐题判定](comparison.csv)覆盖[固定的 100 题](../../benchmark/stratified100.json)。Reader 使用 qwen3.7-flash，Judge 使用 qwen3.8-flash，均采用初次实验记录。1 表示答对，0 表示答错。

## 主消融实验

固定 L2，控制 Reader 是否看到 L1 原文和 L3 事实。各组候选内容按层保持一致，完整保留候选文本。各组实际输入长度不同。

| L1 开关 | 关闭 L3 | 开启 L3 |
|---|---:|---:|
| 关闭 L1 | l2_only 56% | l2_l3 58% |
| 开启 L1 | l1_l2_full 69% | fusion_full 72% |

关闭 L1 的两列数据来自[原分层实验](../longmemeval100.csv)。L1 使用带会话时间的 BM25 原始消息 Top-10。L3 包含 L2 关联事实与直接检索事实。

## 实验数据

各目录收录实际上下文、逐题回答、Reader 清单、初次评分 scores.json 和 Judge 指标。两个 L1 单层实验在各自目录中使用同名的 l1_only.json，汇总表按来源区分。

| 目录 | 汇总列 | 准确率 | 配置 |
|---|---|---:|---|
| [provenance](provenance/) | provenance_l1 | 46% | L2 命中溯源，仅提供原文，无会话时间，单条 750 字符、合计 4600 字符上限 |
| [direct](direct/) | direct_l1 | 64% | 独立 L1 检索，带会话时间，保留完整消息 |
| [fusion](fusion/) | fusion_4600 | 71% | L2、L3、独立 L1 依次拼接，合计上限 4600 字符 |
| [fusion](fusion/) | fusion_full | 72% | 同一组候选全部保留 |
| [pairs](pairs/) | l1_l2_full | 69% | L2 加独立 L1 |
| [pairs](pairs/) | l1_l3_full | 73% | L3 直接检索最多 4 条，加独立 L1 |

l1_l3_full 使用已有的联合提取事实库。该组和 fusion_full 的 L3 召回策略不同，两组分差无法单独归因于 L2。
