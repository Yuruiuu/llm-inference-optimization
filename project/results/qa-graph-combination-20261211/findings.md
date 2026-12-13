# 突发负载的跨层组合实验

同一 A100 和 BF16 模型，按两轮固定突发轨迹评估四组。每组两轮各 47 个请求。网关在两轮内以相反顺序和直连对比。每次仅运行一个 vLLM 模型实例。

- 原生直连。短请求首 token P95 2.108 秒，长请求首 token P95 2.362 秒，Goodput 0.964 请求/秒，完成 94/94。短请求达标 46/64，长请求达标 0/30。
- 仅网关。短请求首 token P95 0.855 秒，长请求首 token P95 3.953 秒，Goodput 1.110 请求/秒，完成 94/94。短请求达标 45/64，长请求达标 8/30。
- 仅精简捕获。短请求首 token P95 2.081 秒，长请求首 token P95 2.332 秒，Goodput 0.987 请求/秒，完成 94/94。短请求达标 46/64，长请求达标 1/30。
- 精简捕获与网关。短请求首 token P95 0.860 秒，长请求首 token P95 3.989 秒，Goodput 1.071 请求/秒，完成 94/94。短请求达标 44/64，长请求达标 7/30。

相对原生直连，组合的短请求 P95 变化为 -59.2%，长请求 P95 变化为 +68.9%，Goodput 变化为 +11.1%。

相对仅网关，组合的短请求 P95 为 0.860 对 0.855 秒，Goodput 为 1.071 对 1.110 请求/秒。

组合方案的长请求最大网关等待为 3.81 秒。

P95 与 Goodput 为两轮中位数。共享 GPU 上的两轮结果用于判断此负载下的权衡。参考答案词项重叠与生成长度均见 summary.json。词项重叠只用于基础核对。
原始计时、指标与轨迹位于各组子目录，汇总见 summary.json。

在项目根目录复现时，先指定已达到门槛的独立捕获实验结果目录，再指定新的输出目录。

```bash
.venv/bin/python scripts/run_graph_combination.py results/qa-graph-20261211 results/qa-graph-combination-repeat
.venv/bin/python scripts/analyze_graph_combination.py results/qa-graph-combination-repeat
.venv/bin/python scripts/write_graph_combination_findings.py results/qa-graph-combination-repeat
```

一次进程暂停导致超时。该轮保存在 interrupted/，汇总采用补跑后通过完整性检查的八轮。
