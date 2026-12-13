# 单卡大模型文档问答服务的跨层性能优化

实验包含应用层的长度感知准入，以及 GPU 执行层的 CUDA Graph 捕获尺寸精简。模型为 Qwen2.5-7B-Instruct BF16，原生引擎为 vLLM 0.8.5 V1。

## 1. 离线复核

在本目录用 Python 3.10 或更新版本执行。只使用标准库，无需 GPU、依赖安装、联网或模型权重。

```bash
python3 scripts/verify_archive.py
```

此命令核验两份上游数据的 SHA-256，由逐请求数据、指标与采样重算每轮汇总，再在临时目录重算基线、网关校准与评测、配置选择、图捕获、组合对照、Profiler、输出质量结果。归档保持原样。预计看到 `passed: true`。逐条输出对照见 `results/qa-output-check/paired-outputs.jsonl`，语义示例见该目录的 `case-review.md`。

## 2. Linux / GPU 从头准备

实验环境为 Ubuntu 22.04 x86_64、CPython 3.10.12、NVIDIA A100 80 GB PCIe、驱动 580.173.02，Python 自带 PyTorch 2.6.0 CUDA 12.4 运行时。需要 Bash、curl、nvidia-smi、可创建 venv 的 Python 3.10、建议至少 35 GiB 空闲存储和 40 GiB 空闲 GPU 显存。供性能对照的 GPU 尽量空闲。逻辑 GPU 0 由启动脚本选择。端口 8108、8118–8121 只监听环回地址。使用课程实验专用实例，确保这些端口可用。GPU 测试时各组共用一个服务端，勿并行施压。

```bash
bash scripts/setup_linux.sh
.venv/bin/python scripts/service.py start
```

配置文件是 `configs/baseline.json`。等待 `curl -fsS http://127.0.0.1:8108/health` 成功，随后运行 `.venv/bin/python scripts/smoke_test.py`。启动日志在 `logs/server.log`。启动至就绪取决于权重与编译缓存状态。

安装流程从 PyPI 和 PyTorch wheel 源取得带 SHA-256 的固定依赖，从 ModelScope 下载清单所列逐文件版本的权重、tokenizer 与配置并校验。模型约 15 GB。已有同版模型可放入 `models/Qwen2.5-7B-Instruct/`，使用 `bash scripts/setup_linux.sh --verify-only` 做校验。已有原始 wheel 目录时可设置绝对路径 `WHEELHOUSE=/path/to/wheels`；其文件名与 SHA-256 见 `environment/cu124-wheel-sha256.txt`，它也可用于离线安装和版本审计。模型权重、虚拟环境、依赖 wheel 与缓存请按此流程准备。

数据已固定在 `data/qa/`。可用 `.venv/bin/python scripts/prepare_workload.py` 从同目录两份原始数据重建 `requests.jsonl` 和清单；采样种子与原始数据 URL、哈希见 `data/qa/manifest.json`。区分完整上下文模板长度和带压测缓存标识的实际计费长度。

## 3. 测量顺序

从本目录执行。每组生成新的复现目录。不同日期的结果可因 GPU 背景负载和缓存状态而变化；重跑用于检查趋势，离线复核用于重算报告原值。

### 基线与 GPU 诊断

```bash
P=.venv/bin/python
bash scripts/run_qa_baseline.sh results/baseline-repeat
"$P" scripts/analyze_qa.py results/baseline-repeat
```

可选 Profiler 诊断需要从专用实例切换到带 PyTorch Profiler 的实例，结束后恢复服务。以下入口默认覆盖历史路径，请在**第二份解压副本**执行；原始提交包保留归档证据。

```bash
bash scripts/profile_qa.sh
"$P" scripts/analyze_qa_profile.py results/qa-profiler
```

初始复现验收可使用包内从首段突发切出的 8 条请求：

```bash
"$P" scripts/replay_qa.py --scenario burst --rep 1 \
  --trace results/qa-reproduction/trace-smoke.json --retag \
  --cache-namespace "smoke-$(date +%s)" --output results/live-replay-repeat
```

### 应用层网关

```bash
G=results/gateway-repeat
mkdir -p "$G/calibration"
cp results/qa-gateway/calibration/trace.json "$G/calibration/"
bash scripts/run_qa_gateway.sh calibrate "$G"
"$P" scripts/analyze_gateway.py "$G" calibration
LONG_LIMIT=$("$P" scripts/select_qa_gateway.py "$G")
bash scripts/run_qa_gateway.sh evaluate "$G" "$LONG_LIMIT"
"$P" scripts/analyze_gateway.py "$G" evaluation
```

正式评测使用归档基线目录的固定轨迹；历史参数选中 `2`。校准选择若因共享 GPU 波动变化，可用参数 `2` 另外复跑历史配置并写到一个新目录。

### GPU 执行层与组合对照

以下命令按默认、精简、精简、默认的顺序重启项目实例，等待就绪并热身，退出后恢复基线。启动前确认没有其他客户端使用该实例。Profiler 样本不计入稳态主结果。组合回放固定使用课程实验选出的长请求上限 2。

```bash
C=results/graph-repeat
B=results/combination-repeat
"$P" scripts/run_graph_study.py --output "$C"
"$P" scripts/analyze_graph_study.py "$C"
"$P" scripts/analyze_graph_profile.py "$C"
"$P" scripts/run_graph_combination.py "$C" "$B"
"$P" scripts/analyze_graph_combination.py "$B"
"$P" scripts/write_graph_combination_findings.py "$B"
"$P" scripts/service.py stop
```

组合脚本要求本次 CUDA Graph 对照先满足预设门槛。如共享卡负载使本次对照未达门槛，保留本次结果；以归档 `results/qa-graph-20261211` 作为入口，可按历史精简配置另行检查组合结论。一次中断的原始产物见归档 `interrupted/`，正式汇总使用通过完整性检查的补跑。

## 4. 数据和复现证据

- `data/qa/` 含原始 SQuAD v1.1 dev、LongBench MultiFieldQA-en 子集与 115 条固定问答。来源与归属见该目录 README。
- `results/qa-baseline/`、`qa-gateway/`、`qa-graph-20261211/`、`qa-graph-combination-20261211/` 含逐请求 SSE 拼接文本、完成状态、计时、到达轨迹、GPU/服务采样、Prometheus 前后快照及汇总。每个回放目录下的 `requests.jsonl` 是逐请求原始记录。
- `results/qa-profiler/` 和图实验的两份 `traces/` 含三份压缩 Kineto 原轨迹。可用 Perfetto 载入解压后的 JSON。
- `results/qa-reproduction/` 含离线复算凭据、GPU 环境验证和小规模实跑证据。
- `environment/` 含原实验的软件/硬件记录、模型版本与 SHA-256、依赖 wheel 哈希。历史日志中的主机标识和无关进程私有路径已遮盖。
- 问答模型与可运行依赖由上述锁定配置复现。Codex GPT-6 辅助开发、实验检查与报告整理，复算和质量评分由包内确定性脚本完成，无须访问 Codex 或外部评审模型。
