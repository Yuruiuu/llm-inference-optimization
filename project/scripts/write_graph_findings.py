"""Write the experiment conclusion from validated machine-readable results."""

import argparse
import json
from pathlib import Path


def main(root):
    data = json.loads((root / "summary.json").read_text())
    startup = data["startup"]
    results = data["steady_state"]
    default, compact = (startup[v] for v in ("default", "compact"))
    verdict = (
        "精简方案达到预设门槛，进入与长度感知网关的组合验证。"
        if data["accepted"] else
        "精简方案节省了捕获开销，稳态指标未全部通过门槛。默认服务保留 67 个尺寸，本轮不进入组合验证。"
    )
    lines = [
        "# CUDA Graph 捕获尺寸对照", "",
        "2026 年 12 月 11 日在共享 A100 上使用同一 BF16 模型和 vLLM 0.8.5 V1。"
        "四次启动按默认、精简、精简、默认排列。12 次正式负载回放共 504 次请求。", "",
        verdict, "",
    ]
    fields = (
        ("图捕获耗时", "capture_s", "秒"),
        ("图捕获期间显存增量", "capture_gib", "GiB"),
        ("服务到健康就绪", "ready_s", "秒"),
        ("就绪后服务进程显存", "project_gpu_mib_after_ready", "MiB"),
        ("权重加载耗时", "weight_loading_s", "秒"),
        ("KV 容量", "kv_tokens", "token"),
    )
    for label, key, unit in fields:
        before, after = default[key], compact[key]
        lines.append(
            f"- {label}的两次中位数由 {before['median']:g} {unit} 变为 "
            f"{after['median']:g} {unit}。原值分别是 {before['values']} 和 {after['values']}。"
        )
    lines += [
        "", "权重加载在不同启动之间波动。就绪时间包含模型加载、编译缓存读取和捕获。"
        "捕获阶段单独计时，更直接反映尺寸数量的影响。", "",
    ]
    for scene, label in (("short", "纯短"), ("mixed", "均匀混合"), ("burst", "长请求突发")):
        base, candidate = (results[name][scene] for name in ("default", "compact"))
        metric = data["guardrails"][scene]
        short_metrics = (
            f"首 token P95 {base['short']['p95_ttft_ms']:.1f} → {candidate['short']['p95_ttft_ms']:.1f} ms，"
            f"每 token P95 {base['short']['p95_tpot_ms']:.1f} → {candidate['short']['p95_tpot_ms']:.1f} ms"
        )
        lines.append(f"- {label}。短请求{short_metrics}，Goodput {base['goodput']:.3f} → "
                     f"{candidate['goodput']:.3f} 请求/秒。{'通过' if metric['pass'] else '未通过'}稳态门槛。")
        if "long" in base:
            a, b = base["long"], candidate["long"]
            lines.append(f"  长请求首 token P95 {a['p95_ttft_ms']:.1f} → {b['p95_ttft_ms']:.1f} ms，"
                         f"每 token P95 {a['p95_tpot_ms']:.1f} → {b['p95_tpot_ms']:.1f} ms，"
                         f"达标数 {a['slo_pass']}/{a['n']} → {b['slo_pass']}/{b['n']}。")
    lines += ["", "所有时延与 Goodput 均为两轮中位数，原值见 summary.json。共享 GPU 的背景负载可能影响稳态比较。"]
    profile = root / "profile-summary.json"
    if profile.exists():
        counts = json.loads(profile.read_text())
        lines += ["", f"单独的八请求诊断回放记录到默认组和精简组各 "
                  f"{sum(x['cuda_graph_launch_calls'] for x in counts['default'])} 和 "
                  f"{sum(x['cuda_graph_launch_calls'] for x in counts['compact'])} 次 CUDA Graph 调用。"
                  "分段图执行也会直接提交图外算子，直接 kernel launch 次数无法度量确切的回退比例。"]
    (root / "findings.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    main(parser.parse_args().root)
