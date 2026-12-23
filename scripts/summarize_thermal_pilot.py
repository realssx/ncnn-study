#!/usr/bin/env python3
"""Summarize cold/steady pilot runs from manifest.runner_summary and telemetry."""

import argparse
import csv
import json
import statistics
from pathlib import Path


def read_run(run_dir):
    manifest = json.loads((Path(run_dir) / "manifest.json").read_text(encoding="utf-8"))
    summary = manifest.get("parsed", {}).get("runner_summary", {})
    rows = []
    telemetry_path = Path(run_dir) / "telemetry.csv"
    if telemetry_path.exists():
        with telemetry_path.open(newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
    telemetry = {}
    if rows:
        max_t = max(float(r["t_s"]) for r in rows if r.get("t_s") not in (None, ""))
        last = [r for r in rows if float(r["t_s"]) >= max(0.0, max_t - 60.0)]
        for field in ("gpu_temp_c", "gpu_power_w", "gpu_clock_graphics_mhz", "gpu_util_pct"):
            vals = []
            for r in last:
                try:
                    vals.append(float(r[field]))
                except (KeyError, ValueError):
                    pass
            telemetry[field + "_last60_mean"] = round(sum(vals) / len(vals), 2) if vals else None
        for r in rows:
            if (r.get("clock_event_reasons_hex") or "").lower().endswith("20"):
                telemetry["first_0x20_t_s"] = float(r["t_s"])
                break
    return {"run_id": Path(run_dir).name, "summary": summary, "telemetry": telemetry, "manifest": manifest}


def group_stats(items):
    means = [float(it["summary"]["mean_ms"]) for it in items]
    p50s = [float(it["summary"]["p50_ms"]) for it in items]
    return {
        "n": len(means),
        "run_means_ms": means,
        "mean_ms": statistics.mean(means),
        "sd_ms": statistics.stdev(means) if len(means) > 1 else 0.0,
        "cv_pct": (statistics.stdev(means) / statistics.mean(means) * 100.0) if len(means) > 1 else None,
        "min_ms": min(means),
        "max_ms": max(means),
        "run_p50_ms": p50s,
        "p50_mean_ms": statistics.mean(p50s),
        "p50_sd_ms": statistics.stdev(p50s) if len(p50s) > 1 else 0.0,
        "p50_cv_pct": (statistics.stdev(p50s) / statistics.mean(p50s) * 100.0) if len(p50s) > 1 else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="results/v2")
    ap.add_argument("--cold-run", action="append", required=True)
    ap.add_argument("--steady-run", action="append", required=True)
    ap.add_argument("--out-prefix", required=True)
    ap.add_argument("--title", default="vgg16 · Vulkan · 冷机 vs 热稳态")
    args = ap.parse_args()
    outdir = Path(args.outdir)
    cold = [read_run(outdir / rid) for rid in args.cold_run]
    steady = [read_run(outdir / rid) for rid in args.steady_run]
    c = group_stats(cold)
    s = group_stats(steady)
    diff_ms = s["mean_ms"] - c["mean_ms"]
    diff_pct = diff_ms / c["mean_ms"] * 100.0
    result = {
        "title": args.title,
        "cold": c,
        "steady": s,
        "difference": {"ms": diff_ms, "pct": diff_pct},
        "cold_runs": cold,
        "steady_runs": steady,
    }
    prefix = Path(args.out_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    prefix.with_suffix(".json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# %s" % args.title,
        "",
        "| 组 | n | 各 run 均值 (ms) | 均值 (ms) | SD (ms) | CV% | 最小–最大 (ms) |",
        "|---|---:|---|---:|---:|---:|---:|",
        "| 冷机（clock-settled） | %d | %s | %.5f | %.5f | %.2f | %.4f–%.4f |" % (c["n"], ", ".join("%.4f" % x for x in c["run_means_ms"]), c["mean_ms"], c["sd_ms"], c["cv_pct"] or 0, c["min_ms"], c["max_ms"]),
        "| 热稳态窗口 | %d | %s | %.5f | %.5f | %.2f | %.4f–%.4f |" % (s["n"], ", ".join("%.4f" % x for x in s["run_means_ms"]), s["mean_ms"], s["sd_ms"], s["cv_pct"] or 0, s["min_ms"], s["max_ms"]),
        "",
        "稳态均值相对冷机差：**%+.5f ms (%+.2f%%)**。两组 n=%d/%d；这是单模型、单机 pilot 证据，仍需第二模型与跨日重复验证，不能外推为普遍结论。" % (diff_ms, diff_pct, c["n"], s["n"]),
        "- run 级 p50：冷机均值 %.5f ms（各 %s），稳态均值 %.5f ms（各 %s）→ %+.5f ms (%+.2f%%)。" % (c["p50_mean_ms"], "、".join("%.4f" % x for x in c["run_p50_ms"]), s["p50_mean_ms"], "、".join("%.4f" % x for x in s["run_p50_ms"]), s["p50_mean_ms"] - c["p50_mean_ms"], (s["p50_mean_ms"] / c["p50_mean_ms"] - 1) * 100.0),
        "- 注意：少数 run 可能出现毫秒级超长尾（如 resnet18 一条稳态 max=138.46ms），会拉高 mean；应同时报告 p50 与 mean，并说明离群。",
        "",
        "## 稳态末 60s 遥测与首次热降频事件",
        "",
        "| run | 温度均值 °C | 功耗均值 W | 图形时钟均值 MHz | 利用率均值 % | 首次 0x20 (s) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for it in steady:
        t = it["telemetry"]
        lines.append("| %s | %s | %s | %s | %s | %s |" % (it["run_id"], t.get("gpu_temp_c_last60_mean"), t.get("gpu_power_w_last60_mean"), t.get("gpu_clock_graphics_mhz_last60_mean"), t.get("gpu_util_pct_last60_mean"), t.get("first_0x20_t_s", "—")))
    lines += ["", "## 冷机各 run", ""]
    for it in cold:
        lines.append("- `%s` — mean %.4f ms, p50 %.4f ms, sd %.4f ms, count %s" % (it["run_id"], it["summary"]["mean_ms"], it["summary"]["p50_ms"], it["summary"]["sd_ms"], it["summary"].get("count")))
    lines += ["", "## 稳态各 run", ""]
    for it in steady:
        lines.append("- `%s` — mean %.4f ms, p50 %.4f ms, sd %.4f ms, count %s" % (it["run_id"], it["summary"]["mean_ms"], it["summary"]["p50_ms"], it["summary"]["sd_ms"], it["summary"].get("count")))
    prefix.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"out_prefix": str(prefix), "cold_n": c["n"], "steady_n": s["n"], "diff_ms": diff_ms, "diff_pct": diff_pct}, ensure_ascii=False))


if __name__ == "__main__":
    main()
