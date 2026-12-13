# 在线文档问答基线负载

短请求来自 SQuAD v1.1 dev 的真实维基百科段落。长请求来自 LongBench MultiFieldQA-en 的真实文档。保留完整上下文，按 Qwen 聊天模板计算输入长度。脚本每份上下文抽一个问题，分成校准和评测池。来源、文件摘要和抽样随机种子见 `manifest.json`。

原始数据可从清单中的上游地址取得。LongBench 存档只需提取 `data/multifieldqa_en.jsonl`。将两个源文件放在本目录，执行主目录下的 `.venv/bin/python scripts/prepare_workload.py` 生成固定请求集。

## 回放

在项目根目录运行。默认引擎须就绪且没有其他本项目客户端请求。

```bash
bash scripts/run_qa_baseline.sh results/qa-baseline-repeat
.venv/bin/python scripts/analyze_qa.py results/qa-baseline-repeat
```

每轮安排 32 条短请求，每隔 0.75 秒到达。混合场景以 1.4 秒间隔加 15 条长请求。突发场景使用同样的 15 条长请求，在第 3、9、15 秒开始，每次集中发送 5 条。同一轮的短请求内容和到达时刻相同，混合场景与突发场景的长请求内容也相同。三个重复使用不同的固定抽样顺序，并轮换场景次序。

vLLM 默认开启前缀缓存。每个场景运行将唯一的批次标识放在系统提示词前部，减少跨场景复用全文的影响。缓存命中按各轮查询及命中区块计数记录。完整 prompt token 数以 API usage 为准。用下列命令回放同一组到达和请求。精确重放前建议使用刚启动的服务，避免二次使用相同标识导致热缓存改变结果。

```bash
.venv/bin/python scripts/replay_qa.py --scenario burst --rep 1 \
  --trace results/qa-baseline/r1-burst/trace.json --output results/replay-debug
```

## 度量

- TTFT 从计划到达时刻到首个非空 SSE 内容块。脚本同时记录实际派发偏移。TPOT 从首个到最后一个非空内容块的时间除以生成 token 数减一。
- 工程目标在预实验后、正式评测前固定。短请求 TTFT 不超过 200 ms，长请求不超过 1000 ms，TPOT 均不超过 30 ms；单 token 回答不适用 TPOT。
- Goodput 为成功且同时达标的请求数除以从首个计划到达窗口起点到最后响应结束的秒数。失败计入达标率分母。
- 排队、prefill、decode 使用每次回放前后的 vLLM Prometheus 计数与总时间差。服务端统计是场景整体均值。GPU 使用率是整张共享卡的采样值。服务端队列和显存是约 0.5 秒一次的采样，可能错过瞬时峰值。
- 每次回放保存 trace、逐请求输出与时延、采样、Prometheus 统计及汇总。汇总报告使用三轮 P95 的中位数，并保留每轮值。数据量用于初步定位和对照，不用于估计稳定的 P99。

## 数据归属

- SQuAD v1.1 dev 由 Rajpurkar 等发布，原文来自 Wikipedia，保留原始文件并在回放集中提取部分原文和问答。上游项目及许可见 [SQuAD](https://rajpurkar.github.io/SQuAD-explorer/) 和 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)。
- MultiFieldQA-en 为 Bai 等发布的 LongBench v1 数据文件，文档来源由原始记录保留。上游见 [LongBench v1](https://github.com/THUDM/LongBench/tree/main/LongBench) 和 [数据卡](https://huggingface.co/datasets/zai-org/LongBench)。
