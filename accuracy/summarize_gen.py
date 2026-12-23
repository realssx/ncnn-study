#!/usr/bin/env python3
"""Summarize fp32/int8 greedy generation samples (3 prompts, qualitative only)."""
import difflib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = {"fp32": "20261223-gen-qwen3-fp32", "int8_block64": "20261223-gen-qwen3-int8"}

def load(rid):
    return json.loads((ROOT / "results" / "v2" / rid / "gen_result.json").read_text(encoding="utf-8"))

def answer(out):
    return out.split("</think>", 1)[-1].strip() if "</think>" in out else out.strip()

a = load(RUNS["fp32"])
b = load(RUNS["int8_block64"])
if len(a["samples"]) != len(b["samples"]) or any(x["prompt"] != y["prompt"] for x, y in zip(a["samples"], b["samples"])):
    raise SystemExit("prompt mismatch")
rows = []
for i, (x, y) in enumerate(zip(a["samples"], b["samples"]), 1):
    ax, ay = answer(x["output"]), answer(y["output"])
    rows.append({
        "index": i, "prompt": x["prompt"], "fp32_output": x["output"], "int8_output": y["output"],
        "fp32_answer": ax, "int8_answer": ay, "exact_answer_match": ax == ay,
        "char_similarity": difflib.SequenceMatcher(None, ax, ay).ratio(),
        "fp32_gen_seconds": x.get("gen_seconds"), "int8_gen_seconds": y.get("gen_seconds"),
    })
out = {
    "schema": "qwen3_generation_pilot_v1",
    "protocol": {
        "decoding": a["decoding"], "prompt_format": a["prompt_format"], "threads": a["threads"],
        "prompts": "accuracy/gen_prompts_v1.txt", "note": "/no_think appended to each prompt; raw output includes empty <think> tags",
    },
    "samples": rows,
    "caveats": [
        "Only 3 hand-written prompts; qualitative pilot, not an accuracy benchmark.",
        "No repeated sampling/other temperatures; greedy max_new_tokens=48; no explicit termination flag recorded.",
        "Text differences in 1/3 prompts do not imply degradation; both answers are semantically similar and plausible.",
    ],
}
an = ROOT / "results" / "v2" / "analysis"
(an / "qwen3-generation-pilot.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
lines = [
    "# qwen3_0.6b fp32 vs int8 · 生成样例 pilot（2026-12-23）",
    "",
    "提示：`accuracy/gen_prompts_v1.txt` 3条（英文事实、算术、中文解释），每条附 `/no_think`；greedy（do_sample=0）、repetition_penalty=1.0、max_new_tokens=48、CPU threads=8、Qwen chat template；原始输出保留空 `<think>\\n\\n</think>` 标签。",
    "这是**定性样例**，不是准确率评测。",
    "",
    "| # | 提示 | fp32 答案（去空think） | int8 答案（去空think） | 完全一致? | 字符相似度 |",
    "|---:|---|---|---|---:|---:|",
]
for r in rows:
    def esc(s):
        return s.replace("|", "\\|").replace("\n", "<br>")
    lines.append("| %d | %s | %s | %s | %s | %.2f |" % (
        r["index"], esc(r["prompt"].replace(" /no_think", "")), esc(r["fp32_answer"]), esc(r["int8_answer"]),
        "是" if r["exact_answer_match"] else "否", r["char_similarity"]))
lines += [
    "",
    "## 观察",
    "",
    "- 前两条答案去除空 think 标签后 fp32/int8 **完全一致**：Paris；“17 × 23 = 391. Final answer: 391.”（两者都答对）。",
    "- 第三条中文解释语义相同、措辞不同：fp32“持续的计算需求会增加硬件的负担，导致性能下降”；int8“处理器需要持续处理大量计算任务”。不能把措辞差异当成质量下降。",
    "- 只有3条手写提示、未重复采样、未记录显式结束标志；生成速度 `gen_seconds` 只是同机同设置下的参考（fp32 总生成秒数 %s，int8 %s），不是正式加速比。" % ("/".join("%.2f" % r["fp32_gen_seconds"] for r in rows), "/".join("%.2f" % r["int8_gen_seconds"] for r in rows)),
    "- 与 PPL/任务准确率一起看：三者都说明在该小样本上 int8 未见明显质量崩塌，但都没有足够统计功效宣称“量化无损/更准”。",
    "",
    "原始 run：`results/v2/%s`、`results/v2/%s`（各含 gen_result.json/manifest/原始日志）。" % (RUNS["fp32"], RUNS["int8_block64"]),
]
(an / "qwen3-generation-pilot.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(json.dumps([{k: r[k] for k in ("index", "exact_answer_match", "char_similarity")} for r in rows], ensure_ascii=False))
