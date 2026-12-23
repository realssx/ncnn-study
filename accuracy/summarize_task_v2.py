#!/usr/bin/env python3
"""Summarize independent tasks_v2 (20 items) and combined tasks_v1+v2 (40 items)."""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = {
    "v1_fp32": "20261223-task-qwen3-fp32", "v1_int8": "20261223-task-qwen3-int8",
    "v2_fp32": "20261223-task2-qwen3-fp32", "v2_int8": "20261223-task2-qwen3-int8",
}

def load(rid):
    return json.loads((ROOT / "results" / "v2" / rid / "task_result.json").read_text(encoding="utf-8"))

def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [max(0.0, c - h), min(1.0, c + h)]

def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(0, min(b, c) + 1)) / (2 ** n)
    return min(1.0, 2 * tail)

def summarize(a, b):
    A, B = {t["id"]: t for t in a["per_task"]}, {t["id"]: t for t in b["per_task"]}
    if list(A) != list(B):
        raise SystemExit("task order mismatch")
    bc = [i for i in A if A[i]["correct"] and B[i]["correct"]]
    bw = [i for i in A if not A[i]["correct"] and not B[i]["correct"]]
    ao = [i for i in A if A[i]["correct"] and not B[i]["correct"]]
    bo = [i for i in A if not A[i]["correct"] and B[i]["correct"]]
    n = len(A)
    return {
        "task_count": n,
        "fp32": {"correct": a["correct"], "accuracy": a["accuracy"], "wilson95": wilson(a["correct"], n), "eval_seconds": a["eval_seconds"]},
        "int8_block64": {"correct": b["correct"], "accuracy": b["accuracy"], "wilson95": wilson(b["correct"], n), "eval_seconds": b["eval_seconds"]},
        "delta_accuracy_pp": (b["correct"] - a["correct"]) / n * 100.0,
        "paired": {"both_correct": bc, "both_wrong": bw, "fp32_only_correct": ao, "int8_only_correct": bo,
                   "mcnemar_exact_two_sided_p": mcnemar_exact(len(bo), len(ao))},
    }

r = {k: load(v) for k, v in RUNS.items()}
out = {"schema": "qwen3_task_accuracy_pilot_v2", "tasks_v2_file": "accuracy/tasks_v2.tsv", "sets": {}}
for name, akey, bkey in (("v1", "v1_fp32", "v1_int8"), ("v2", "v2_fp32", "v2_int8")):
    out["sets"][name] = summarize(r[akey], r[bkey])
# combined rows: concatenate per-task lists (ids are prefixed differently: v1 uses zh_math_01, v2 zh_math_03 etc; check unique)
for suffix in ("fp32", "int8"):
    tasks = r["v1_" + suffix]["per_task"] + r["v2_" + suffix]["per_task"]
    ids = [t["id"] for t in tasks]
    if len(ids) != len(set(ids)):
        raise SystemExit("duplicate task ids in combined set")
    out.setdefault("_combined_raw", {})[suffix] = {
        "total": len(tasks), "correct": sum(1 for t in tasks if t["correct"]),
        "accuracy": sum(1 for t in tasks if t["correct"]) / len(tasks), "per_task": tasks,
        "eval_seconds": r["v1_" + suffix]["eval_seconds"] + r["v2_" + suffix]["eval_seconds"],
    }
out["combined_40"] = summarize(out["_combined_raw"]["fp32"], out["_combined_raw"]["int8"])
del out["_combined_raw"]
out["caveats"] = [
    "tasks_v1 and tasks_v2 are two independently written 20-item fill-in-blank multiple-choice sets; both self-authored, not standardized benchmarks.",
    "v1: fp32 13/20 vs int8 15/20 (int8 +2); v2: fp32 13/20 vs int8 12/20 (int8 -1); direction reverses across sets.",
    "Combined 40: fp32 26/40=65.0%, int8 27/40=67.5%, +2.5pp; discordant int8_only=2, fp32_only=1; McNemar exact two-sided p=1.0, not significant; Wilson CIs overlap.",
    "Do not claim int8 more or less accurate; scoring is continuation avg NLL proxy, no generation/human eval; small self-authored samples.",
]
an = ROOT / "results" / "v2" / "analysis"
(an / "qwen3-task-accuracy-v2-pilot.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

def row(label, s):
    a, b = s["fp32"], s["int8_block64"]
    return "| %s | %d/%d = %.1f%% | %.1f%%–%.1f%% | %d/%d = %.1f%% | %.1f%%–%.1f%% | %+.1f pp | p=%.2f |" % (
        label, a["correct"], s["task_count"], a["accuracy"] * 100, a["wilson95"][0] * 100, a["wilson95"][1] * 100,
        b["correct"], s["task_count"], b["accuracy"] * 100, b["wilson95"][0] * 100, b["wilson95"][1] * 100,
        s["delta_accuracy_pp"], s["paired"]["mcnemar_exact_two_sided_p"])

lines = [
    "# qwen3_0.6b fp32 vs int8 · 任务准确率第二套20题与合并40题（2026-12-23）",
    "",
    "题集：`accuracy/tasks_v2.tsv`（独立新写20题，中英混合填空式多选，答案位置 A/B/C/D=5/8/3/4）与 v1 20题合并。评分同前：题干+选项续写平均 NLL 最小者；CPU threads=8。不是生成式/标准 benchmark。",
    "",
    "| 题集 | fp32 | fp32 Wilson95 | int8_block64 | int8 Wilson95 | Δ(int8−fp32) | McNemar 精确双侧 |",
    "|---|---:|---|---:|---|---:|---:|",
    row("v1（20题）", out["sets"]["v1"]),
    row("v2（20题，新）", out["sets"]["v2"]),
    row("合并（40题）", out["combined_40"]),
    "",
    "## 配对细节",
    "",
]
for name, label in (("v1", "v1"), ("v2", "v2"), ("combined_40", "合并40")):
    s = out["sets"][name] if name in out["sets"] else out["combined_40"]
    p = s["paired"]
    lines.append("- **%s**：both_correct=%d、both_wrong=%d、fp32_only=%d（%s）、int8_only=%d（%s）；McNemar p=%.3f。" % (
        label, len(p["both_correct"]), len(p["both_wrong"]), len(p["fp32_only_correct"]), "、".join(p["fp32_only_correct"]) or "无",
        len(p["int8_only_correct"]), "、".join(p["int8_only_correct"]) or "无", p["mcnemar_exact_two_sided_p"]))
lines += [
    "",
    "## 解读与边界",
    "",
    "- v1：fp32 13/20=65.0%、int8 15/20=75.0%，int8 多对2题（`en_lang_01`、`zh_sci_01`）。",
    "- v2（独立新题）：fp32 **13/20=65.0%**、int8 **12/20=60.0%**，int8 少对1题（`zh_life_02` 一周多少天？）；方向与 v1 相反。",
    "- 合并40题：fp32 **26/40=65.0%**、int8 **27/40=67.5%**，差 **+2.5pp**；Wilson 95% 区间 49.5%–77.9% vs 52.0%–79.9% 大幅重叠；McNemar精确双侧 **p=1.0**，完全不显著。",
    "- 结论：任务准确率上**不能宣称 int8 更准，也不能宣称有损失**；两套独立题方向相反，合计差1–2题，小样本自撰评分只能显示“未见明显差异”。与 PPL(v1翻转/v2小幅一致高约0.9%)一起看，量化影响依指标/样本而异，需标准任务集与更大样本。",
    "- 证据：`results/v2/20261223-task2-qwen3-{fp32,int8}`；v1原始见 `20261223-task-qwen3-*`。`nninsight.evidence` 现会把两套 task_result 合并成 total40/correct等绝对计数。",
]
(an / "qwen3-task-accuracy-v2-pilot.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("v2", out["sets"]["v2"]["fp32"]["correct"], out["sets"]["v2"]["int8_block64"]["correct"], "combined", out["combined_40"]["fp32"]["correct"], out["combined_40"]["int8_block64"]["correct"], "p", out["combined_40"]["paired"]["mcnemar_exact_two_sided_p"])
print("v2 paired", {k: out["combined_40"]["paired"][k] for k in ("mcnemar_exact_two_sided_p",)})
