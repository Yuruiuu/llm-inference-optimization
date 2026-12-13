# 文档问答网关调度实验

同一个 vLLM 实例分别接受直连、FIFO 网关和长度感知网关的请求。网关只监听回环地址，上游仍为 127.0.0.1:8108。两种网关均使用 Qwen 聊天模板计算输入 token，并限制总在途请求数为 8。在途从网关转发开始计到 SSE 响应结束。

长度感知策略将至少 1024 token 的输入视为长请求。常规情况下优先转发短请求。最早的长请求等待 750 ms 后，若有长请求名额，在下一次派发时优先。长请求名额上限是硬限制。750 ms 是优先级提升阈值，实际等待随名额释放时间变化。提交给 vLLM 的请求继续由 vLLM 调度。

预留校准集包括 12 条短请求和两批共 12 条长请求。遍历长请求并发上限 1、2、3。本次校准后、正式评测前确定的选择条件要求候选全部成功且短请求 P95 TTFT 相对 FIFO 至少下降 25%。满足条件时按整体 Goodput 选取，随后依次比较长、短请求 P95 TTFT。参数和候选数据见 `selection.json`、`calibration-summary.json` 及校准原始记录。首次校准遇到 GPU 工作进程暂停，相关请求超时。恢复进程后重新执行全部校准。中断记录保留在 `calibration/interrupted-direct/`。

评测复用原基线的 9 条固定轨迹，分别回放 3 种接入方式。每次用新的系统提示批次标识限制跨回放前缀缓存。问答文本与计划到达时间成对对齐。不同标识可能使少量 prompt token 数变化。每轮记录缓存命中块比例。短和长请求 TTFT 阈值分别为 200 ms 和 1000 ms。TPOT 均为 30 ms。TTFT 从客户端计划到达算起，包含网关等待。Goodput 为达标且成功的请求除以回放持续时间。网关等待取入队到准入的时间，并随响应头记录。P95 先按每轮计算，再取三轮中位数。达标及完成请求数跨轮加总。

GPU 是共享设备。整卡利用率含其他进程的活动。FIFO 和长度感知网关实验顺序跨轮轮换，仍可能受不同时间的共享负载影响。

复现时可在项目根目录新建结果目录，复制 `calibration/trace.json` 后执行：

```bash
mkdir -p results/qa-gateway-repeat/calibration
cp results/qa-gateway/calibration/trace.json results/qa-gateway-repeat/calibration/
bash scripts/run_qa_gateway.sh calibrate results/qa-gateway-repeat
.venv/bin/python scripts/analyze_gateway.py results/qa-gateway-repeat calibration
limit="$(.venv/bin/python scripts/select_qa_gateway.py results/qa-gateway-repeat)"
bash scripts/run_qa_gateway.sh evaluate results/qa-gateway-repeat "$limit"
.venv/bin/python scripts/analyze_gateway.py results/qa-gateway-repeat evaluation
```
