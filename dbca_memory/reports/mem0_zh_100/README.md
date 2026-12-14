# Mem0-ZH 中文 LongMemEval 100 题

[固定题号](../../benchmark/stratified100.json)共覆盖 4,707 段会话。Mem0-ZH 答对 64/100，原生 Mem0 答对 45/100。两组共同答对 34 题，仅中文适配版答对 30 题，仅原生版答对 11 题，共同答错 25 题。[逐题对照](results.csv)中 1 表示答对，0 表示答错。

中文适配版启用 --zh-prompt，使用中文提取提示、结构化输出和 4096 token 提取上限。组间差异包含这些设置的共同影响。建库与答题使用 qwen3.7-flash，裁判使用 qwen3.8-flash，后端均为 openai。

建库从检查点续跑，中途曾以 8 并发运行，最终以 16 并发复用 73 题并补齐 27 题。native_inputs.json 中的阶段耗时及调用统计只覆盖最后一次运行。Reader 和 Judge 均使用 16 并发。

| 文件 | 内容 |
|---|---|
| [ingest_done.json](ingest_done.json) | 100 份逐题建库检查点汇总 |
| [native_inputs.json](native_inputs.json) | 每题检索命中、上下文与阶段指标 |
| [native_mem0.json](native_mem0.json) | Reader 逐题回答 |
| [manifest.json](manifest.json) | Reader 配置、题号和指标 |
| [scores.json](scores.json) | Judge 逐题判定 |
| [judge_metrics.json](judge_metrics.json) | Judge 运行指标 |
