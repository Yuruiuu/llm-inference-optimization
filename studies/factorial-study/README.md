# 动态准入的 2×2 机制消融

本实验接续单卡文档问答课程项目。保持 A100 80 GB、Qwen2.5-7B-Instruct BF16、vLLM 0.8.5 V1 及其原生 CUDA Graph 配置。沿用前一轮独立校准选出的 9,000 token 预算，各组共用八个总在途名额。正式对照复用上一轮的常规突发和留出突发轨迹，每场景三个配对块，每块 24 条短请求和 12 条长请求。全部方案在同一台共享 GPU 上串行回放；前五个块中每种方案各占一次不同的组内位置，第六块使用反序。源问答来自 [SQuAD v1.1 dev](https://rajpurkar.github.io/SQuAD-explorer/) 和 [LongBench MultiFieldQA-en](https://huggingface.co/datasets/zai-org/LongBench)。固定问答集与源数据校验清单在 `data/qa/`，两份上游原文件在课程主包。

## 对照组

- `length` 是固定长度感知参照，长请求在途最多 2 条。
- `budget` 用已转发但尚无首条非空 SSE 文本的请求所占用的输入 token 数做准入。首文本到达时释放 token，流结束才释放并发名额。
- `reserve` 在 `budget` 上加入短请求在排队或在途时为其预留 1,024 token 的规则。
- `protect` 在 `budget` 上加入长请求等待达到 750 ms 后的预算保护。老长请求暂时放不下时暂停新准入，直到它能进入。
- `adaptive` 同时开启预留和保护。

各预算组均保留原先的软老化规则，等待达到 750 ms 且立即能放入的长请求优先。保护开关增加的是**预算不够时主动停止其他准入**和定时唤醒。750 ms 是优先级触发时间。预算是网关侧输入长度代理，其中包括引擎排队时间，按输入总长度计费。

## 复现步骤

解压后用 Python 3.10 或更新版本离线重算。分析脚本核验固定数据哈希、配对请求、生成完成状态、每轮测量汇总、预算上限与释放、事件顺序、队列积分和实验顺序，并重新生成三个汇总文件。输出配对脚本另行核对参考答案词项命中和长度截断。

```bash
python3 scripts/analyze_factorial.py results/factorial
python3 scripts/compare_admission_outputs.py results/factorial
```

实跑可复用原课程环境。或执行 `bash scripts/setup_linux.sh` 安装带 SHA-256 锁定的依赖和模型。使用该环境在本目录启动专用基线，默认监听 127.0.0.1:8108，模型别名 `course-baseline`。网关环回端口 8122、8123、8124、8126、8127 需可用。

```bash
PY=.venv/bin/python
"$PY" scripts/service.py start
# 等到 curl -fsS http://127.0.0.1:8108/health 成功
"$PY" scripts/test_admission.py -v
"$PY" scripts/run_factorial.py --output results/factorial-repeat
"$PY" scripts/analyze_factorial.py results/factorial-repeat
```

同一输出目录可在中断后续跑。已完成的配对块保留，未完成的移动到 `interrupted/`。已归档的实验结果用新的解压副本复核。

## 结果数据

- `results/factorial/summary.json` 为各组的三轮中位数和配对效应。配对效应先在同轮求差，再取三轮中位数。交互项是开保护时预留的效应减去关保护时预留的效应。
- `repetitions.csv` 为逐组回放指标，包括仅根据 TTFT 判断的短请求 200 ms 达标率。Goodput 除了短、长 TTFT 的 200 ms、1,000 ms 目标，还同时考核 TPOT 30 ms。
- `priority-windows.csv` 记录每个长请求优先派发点前后的短队列长度、到下一次短请求准入的间隔（ms）以及下一条短请求的实际等待。只有派发时已有短请求排队的样本用于队列积压对照。若之后没有短请求派发，该字段为空。
- 事件轨迹由同一网关进程的单调时钟记录。短队列非空时长从事件之间的区间积分。保护与短队列积压重叠的时长是观测到同时发生的时间。独立缓存标签带来的实际提示词长度偏差保存在逐轮 CSV。
- 每个回放目录收录 `requests.jsonl`、源/重打标签轨迹、指标快照、GPU 采样、网关账目和事件流。录制开关对同轮五个方案保持一致。
