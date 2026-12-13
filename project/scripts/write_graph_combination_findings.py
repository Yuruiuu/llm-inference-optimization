"""Write the combined experiment results and their interpretation."""

import argparse
import json
from pathlib import Path


def main(root):
    results = json.loads((root / "summary.json").read_text())
    labels = (
        ("原生直连", "default/direct"),
        ("仅网关", "default/gateway"),
        ("仅精简捕获", "compact/direct"),
        ("精简捕获与网关", "compact/gateway"),
    )
    lines = [
        "# 突发负载的跨层组合实验",
        "",
        "同一 A100 和 BF16 模型，按两轮固定突发轨迹评估四组。每组两轮各 47 个请求。"
        "网关在两轮内以相反顺序和直连对比。每次仅运行一个 vLLM 模型实例。",
        "",
    ]
    for label, name in labels:
        run = results[name]
        short, long = (run["groups"][key] for key in ("short", "long"))
        lines.append(
            f"- {label}。短请求首 token P95 {run['short_ttft_p95_ms'] / 1000:.3f} 秒，"
            f"长请求首 token P95 {run['long_ttft_p95_ms'] / 1000:.3f} 秒，"
            f"Goodput {run['goodput_rps']:.3f} 请求/秒，完成 {run['success']}/94。"
            f"短请求达标 {short['slo_pass']}/{short['n']}，长请求达标 {long['slo_pass']}/{long['n']}。"
        )
    base = results["default/direct"]
    both = results["compact/gateway"]
    gateway = results["default/gateway"]
    short_change = 100 * (both["short_ttft_p95_ms"] / base["short_ttft_p95_ms"] - 1)
    long_change = 100 * (both["long_ttft_p95_ms"] / base["long_ttft_p95_ms"] - 1)
    goodput_change = 100 * (both["goodput_rps"] / base["goodput_rps"] - 1)
    lines += [
        "",
        f"相对原生直连，组合的短请求 P95 变化为 {short_change:+.1f}%，"
        f"长请求 P95 变化为 {long_change:+.1f}%，Goodput 变化为 {goodput_change:+.1f}%。",
        "",
        f"相对仅网关，组合的短请求 P95 为 {both['short_ttft_p95_ms']/1000:.3f} 对 "
        f"{gateway['short_ttft_p95_ms']/1000:.3f} 秒，Goodput 为 {both['goodput_rps']:.3f} 对 "
        f"{gateway['goodput_rps']:.3f} 请求/秒。",
        "",
        f"组合方案的长请求最大网关等待为 {both['groups']['long']['max_gateway_queue_ms'] / 1000:.2f} 秒。",
        "",
        "P95 与 Goodput 为两轮中位数。共享 GPU 上的两轮结果用于判断此负载下的权衡。"
        "参考答案词项重叠与生成长度均见 summary.json。词项重叠只用于基础核对。",
        "原始计时、指标与轨迹位于各组子目录，汇总见 summary.json。",

        "",
        "在项目根目录复现时，先指定已达到门槛的独立捕获实验结果目录，再指定新的输出目录。",
        "",
        "```bash",
        ".venv/bin/python scripts/run_graph_combination.py results/qa-graph-20261211 results/qa-graph-combination-repeat",
        ".venv/bin/python scripts/analyze_graph_combination.py results/qa-graph-combination-repeat",
        ".venv/bin/python scripts/write_graph_combination_findings.py results/qa-graph-combination-repeat",
        "```",
    ]
    if (root / "interrupted").exists():
        lines += ["", "一次进程暂停导致超时。该轮保存在 interrupted/，汇总采用补跑后通过完整性检查的八轮。"]
    (root / "findings.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    main(parser.parse_args().root)
