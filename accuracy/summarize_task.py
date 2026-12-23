#!/usr/bin/env python3
"""Summarize paired multiple-choice task accuracy for fp32 vs int8 (20-item pilot)."""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = {"fp32": "20261223-task-qwen3-fp32", "int8_block64": "20261223-task-qwen3-int8"}

def load(rid):
    return json.loads((ROOT / "results" / "v2" / rid / "task_result.json").read_text(encoding="utf-8"))

def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [max(0.0, center - half), min(1.0, center + half)]

def mcnemar_exact(b, c):
    # exact two-sided binomial test for discordant pairs (p=0.5)
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(0, min(b, c) + 1)) / (2 ** n)
    return min(1.0, 2 * tail)

r = {k: load(v) for k, v in RUNS.items()}
for k in r:
    if r[k]["total"] != 20 or len(r[k]["per_task"]) != 20:
        raise SystemExit("expected 20 tasks for " + k)
a = {t["id"]: t for t in r["fp32"]["per_task"]}
b = {t["id"]: t for t in r["int8_block64"]["per_task"]}
if list(a) != list(b):
    raise SystemExit("task order mismatch")
both_correct = [i for i in a if a[i]["correct"] and b[i]["correct"]]
both_wrong = [i for i in a if not a[i]["correct"] and not b[i]["correct"]]
fp32_only = [i for i in a if a[i]["correct"] and not b[i]["correct"]]
int8_only = [i for i in a if not a[i]["correct"] and b[i]["correct"]]
fk, ik, n = r["fp32"]["correct"], r["int8_block64"]["correct"], r["fp32"]["total"]
out = {
    "schema": "qwen3_task_accuracy_pilot_v1",
    "tasks_file": "accuracy/tasks_v1.tsv",
    "task_count": n,
    "scoring": "multiple_choice_continuation_avg_nll (min avg NLL over option continuation tokens)",
    "fp32": {"correct": fk, "accuracy": fk / n, "wilson95": wilson(fk, n), "eval_seconds": r["fp32"]["eval_seconds"]},
    "int8_block64": {"correct": ik, "accuracy": ik / n, "wilson95": wilson(ik, n), "eval_seconds": r["int8_block64"]["eval_seconds"]},
    "delta_accuracy_pp": (ik - fk) / n * 100.0,
    "paired": {
        "both_correct": both_correct, "both_wrong": both_wrong,
        "fp32_only_correct": fp32_only, "int8_only_correct": int8_only,
        "discordant_b": len(int8_only), "discordant_c": len(fp32_only),
        "mcnemar_exact_two_sided_p": mcnemar_exact(len(int8_only), len(fp32_only)),
    },
    "caveats": [
        "Self-authored 20-item mixed English/Chinese fill-in-the-blank multiple-choice set; not a standardized benchmark.",
        "20 items gives 5pp granularity; Wilson 95% intervals are wide and overlap.",
        "Continuation average NLL scoring on a 0.6B base/instruction model is a proxy; not generation accuracy and not human eval.",
        "int8 higher by 2 discordant items is not statistically meaningful (McNemar exact p=0.5); do not claim int8 is more accurate.",
        "Only CPU; task accuracy on larger/standard suites and generation samples not done.",
    ],
}
an = ROOT / "results" / "v2" / "analysis"
(an / "qwen3-task-accuracy-pilot.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
lines = [
    "# qwen3_0.6b fp32 vs int8 · 任务准确率 pilot（2026-12-23）",
    "",
    "数据：`accuracy/tasks_v1.tsv`，自撰 20 题中英混合填空式多选（数学/常识/语言/CS/中文等），答案位置打散。",
    "评分：`task_eval.cpp` 对题干+每个选项做同一次全序列前向，取**选项新增 token 的平均 NLL**，最小者为预测答案；同题同 tokenizer/线程（CPU,8 threads）。这不是生成式准确率，也不是标准 benchmark。",
    "",
    "| 模型 | 正确 | 准确率 | Wilson 95% CI | eval s |",
    "|---|---:|---:|---|---:|",
    "| fp32 | %d/%d | %.1f%% | [%.1f%%, %.1f%%] | %.2f |" % (fk, n, fk / n * 100, out["fp32"]["wilson95"][0] * 100, out["fp32"]["wilson95"][1] * 100, out["fp32"]["eval_seconds"]),
    "| int8_block64 | %d/%d | %.1f%% | [%.1f%%, %.1f%%] | %.2f |" % (ik, n, ik / n * 100, out["int8_block64"]["wilson95"][0] * 100, out["int8_block64"]["wilson95"][1] * 100, out["int8_block64"]["eval_seconds"]),
    "",
    "差值 int8−fp32：**%+.1f 个百分点**；配对表：both_correct=%d、both_wrong=%d、fp32_only=%d、int8_only=%d；McNemar 精确双侧 p=%.3f。" % (out["delta_accuracy_pp"], len(both_correct), len(both_wrong), len(fp32_only), len(int8_only), out["paired"]["mcnemar_exact_two_sided_p"]),
    "",
    "## 逐题",
    "",
    "- 两者都对：%s" % "、".join(both_correct),
    "- 两者都错：%s" % "、".join(both_wrong),
    "- 仅 fp32 对：%s" % ("、".join(fp32_only) or "无"),
    "- 仅 int8 对：%s" % ("、".join(int8_only) or "无"),
    "",
    "## 解读与边界",
    "",
    "- 20题小样本：fp32 13/20=65.0%，int8 15/20=75.0%。int8 多对2题（`en_lang_01`、`zh_sci_01`），没有 fp32 独对题。",
    "- **不能说 int8 更准**：McNemar 精确 p=0.5，两个模型正确率的 Wilson 区间大幅重叠；这只是20道自撰题的波动。也不能说任务准确率无损失——样本太小，需要标准/更大任务集与生成样例。",
    "- 与 PPL pilot 对照：seq512 PPL int8 略高 +0.54%、seq128 略低 −0.09%；任务准确率反而 int8 +10pp。方向不一致、幅度都很小，说明“量化对精度的影响”依赖指标与小样本噪声，必须多指标+置信区间+更大样本后才能下结论。",
    "- `eval_seconds` 是任务评分总耗时（fp32 %.2fs vs int8 %.2fs），含共同的词表 log-softmax 与80次前向，不是纯模型加速比。" % (r["fp32"]["eval_seconds"], r["int8_block64"]["eval_seconds"]),
    "- 原始结果：`results/v2/%s/task_result.json`、`results/v2/%s/task_result.json`。" % (RUNS["fp32"], RUNS["int8_block64"]),
]
(an / "qwen3-task-accuracy-pilot.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(json.dumps({k: out[k] for k in ("fp32", "int8_block64", "delta_accuracy_pp")}, ensure_ascii=False, indent=2))
print("paired:", {k: out["paired"][k] for k in ("both_correct", "both_wrong", "fp32_only_correct", "int8_only_correct", "mcnemar_exact_two_sided_p")})
