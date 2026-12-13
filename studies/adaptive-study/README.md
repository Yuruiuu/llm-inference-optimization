# 文档问答动态准入与消融

源数据为 [SQuAD v1.1 dev](https://rajpurkar.github.io/SQuAD-explorer/) 和 [LongBench MultiFieldQA-en](https://huggingface.co/datasets/zai-org/LongBench)。课程主包收录两个上游文件，补充包收录直接用于回放的固定问答集和源数据校验清单。

本目录在已归档的单卡 vLLM 文档问答课题上补做网关方法和消融。与原课程项目使用相同模型、生成设置、SLO 与数据划分。原有 CUDA Graph 实验独立保留，本轮所有路由共用同一原生引擎。

## 方法

- `direct` 直连 vLLM。
- `length` 固定长度感知网关，总在途上限为 8，长请求在途上限为 2，长等待满 750 ms 后优先派发，仍受两个长请求名额限制。
- `budget` 保留总在途上限和短优先规则，将固定的长请求名额改为待首条非空 SSE 内容的请求输入 token 总预算。收到首条非空内容释放 token，流结束才释放并发名额。长请求等待满 750 ms 且可立即放入预算时优先。
- `adaptive` 在 budget 上增加 1,024 token 的短请求预留。有短请求排队或仍在途时，普通长请求适用扣除预留后的预算。最老的长请求等待满 750 ms 时优先使用下一次可用的并发名额和总预算，若暂时放不下，暂停新准入直到足够。该阈值用于优先级切换，实际等待取决于释放事件。

输入 token 总量是网关侧的压力代理，包含在引擎排队或正在预填充的请求。它不会扣除 KV 前缀命中，也不表示 GPU 此刻正在计算的 token 数。调度器对失败、取消、排队和已准入两种阶段分别清理账目。SSE 检查旁路观测，原字节继续流向客户端。非流式响应在完成时释放预算。

校准仅用已有校准池，两轮小突发各对照 9,000 和 12,000 token，按累计达标数除以总用时选预算，同分取更小值。750 ms 和 1,024 token 为预先固定的参数。正式评测在不同的数据划分中作三轮配对，对照四种策略。每轮包含均匀混合、三次等间隔突发，以及从未用于参数选择的两次突发并带短请求到达抖动；每场景有 24 条短请求和 12 条长请求。各策略共享同一引擎，串行回放，每个配对块轮换顺序。缓存标签独立，分析 CSV 同时记录其造成的实际输入 token 数差异。

## 复现

归档 `results/admission/` 后，可用 Python 3.10 或更新版本离线重算，不需要 GPU 或第三方依赖：

```bash
python3 scripts/analyze_admission_study.py results/admission
```

实跑需要 Linux x86_64、Python 3.10、PyTorch 2.6.0 CUDA 12.4、vLLM 0.8.5 环境及锁定版本模型。可复用原课程包环境。需另建环境时，在本目录执行 `bash scripts/setup_linux.sh`，随后用 `.venv/bin/python scripts/service.py start` 启动本目录的专用基线服务。安装需联网获取模型权重和依赖，或使用原包所述 `WHEELHOUSE` 和既有模型。基线实例必须就绪且只用于本实验，监听 `127.0.0.1:8108`，模型别名为 `course-baseline`。网关使用环回端口 8122–8125。把同版本模型目录放在本目录的 `models/Qwen2.5-7B-Instruct/`，或把 `models` 链接到原课程项目的 `models` 目录。

```bash
PY=/path/to/llm-serving-project/.venv/bin/python
"$PY" scripts/test_admission.py -v
"$PY" scripts/run_admission_study.py --output results/admission-repeat
"$PY" scripts/analyze_admission_study.py results/admission-repeat
```

脚本按整个配对块保存完成标记。中止后继续执行同一命令可恢复，半成品移动到 `interrupted/`。切换参数应新建输出目录。仅重跑正式评测须先生成或复制经校验的 `selection.json` 并传 `--phase evaluation`。

## 指标

沿用课程项目的 TTFT 和 TPOT 口径。短/长 TTFT 目标为 200/1,000 ms，TPOT 均 30 ms，Goodput 是同时满足这些条件的成功请求每秒数。报告中 P95、Goodput 和吞吐取三轮各自统计值的中位数，达标数累加。长请求的网关排队 P95 只适用于有网关的方案；直连没有这段计时。

每个回放子目录包含到达轨迹、逐请求生成和时延、服务端计数快照、GPU 采样。带网关的回放额外保存准入状态快照，包括首内容释放、老化优先派发、预算阻塞与峰值。预算阻塞计数按调度尝试累加，可重复计到同一请求。分析脚本验证请求配对、全数成功、账目归零与峰值未超过预算。
