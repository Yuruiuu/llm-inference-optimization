# CUDA Graph 捕获尺寸实验

使用 vLLM 0.8.5 V1、同一 A100、Qwen2.5-7B-Instruct BF16 及既有回放轨迹。只改变 cudagraph_capture_sizes。默认 67 个尺寸，候选 16 个，两组均覆盖到 512 个调度 token。候选保留小尺寸，增大较大尺寸区间。两组 512 token 以上的步骤均走无图执行路径。

启动顺序为默认、精简、精简、默认。两个配置各有两次启动和六次正式回放。每次启动重用磁盘编译缓存，重新加载权重和捕获 CUDA Graph。使用两条独立校准请求预热，再回放对应轮次的 short、mixed、burst 轨迹。第 2 轮正式回放结束后各用相同的八请求子轨迹单独采集 profiler。GPU 为共享设备。

事先采用如下筛选标准。启动到 /health 就绪的中位数至少缩短 15%，或捕获日志的显存增量至少减少 0.10 GiB。每个场景短请求 P95 TTFT 和 P95 TPOT 的重复中位数增幅不超过 10%，整体 Goodput 降幅不超过 10%，成功率保持 100%。另外报告长请求的 TTFT、TPOT 和达标率。两次重复只能支持初步决策。正式时间样本不含 profiler 动态采集区间。

服务器共享同一 GPU 和存储。2026 年 12 月 11 日先恢复 8108 并确认生成正常，再停止原进程，按默认、精简、精简、默认顺序逐一启动。前一次独立端口尝试因第二个实例分配不到 KV 缓存而退出。成功轮次记录于本目录，单实例实验结束后恢复服务。

在项目根目录下使用新的输出路径复现：

```bash
.venv/bin/python scripts/run_graph_study.py --output results/qa-graph-repeat
.venv/bin/python scripts/analyze_graph_study.py results/qa-graph-repeat
.venv/bin/python scripts/analyze_graph_profile.py results/qa-graph-repeat
```

脚本会暂时占用 8108，适合在当前实例空闲时执行。首 token 延迟沿用既有压测口径。每次回放采用新的提示批次标识控制跨轮缓存，实际输入长度可能有少量差别。Profiler 记录了 CUDA Graph 的调用以及直接 kernel launch。分段图执行中会穿插独立提交的算子，因此直接 launch 次数无法转换为回退步比例。

上游实现可对照 vLLM v0.8.5 的 [GPU model runner](https://github.com/vllm-project/vllm/blob/v0.8.5/vllm/v1/worker/gpu_model_runner.py)。它在最大捕获尺寸内按调度 token 数填充到捕获尺寸，超过时走无图执行路径。
