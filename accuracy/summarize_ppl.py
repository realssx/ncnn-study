#!/usr/bin/env python3
"""Summarize qwen3 fp32/int8 PPL pilot runs into JSON/Markdown."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = {
    "fp32_s512": "20261223-ppl-qwen3-fp32",
    "int8_s512": "20261223-ppl-qwen3-int8",
    "fp32_s128": "20261223-ppl-qwen3-fp32-s128",
    "int8_s128": "20261223-ppl-qwen3-int8-s128",
}

def load(rid):
    return json.loads((ROOT / "results" / "v2" / rid / "ppl_result.json").read_text(encoding="utf-8"))

def compact(j):
    return {k: j[k] for k in ("ppl", "nll_sum", "predicted_tokens", "total_tokens", "windows", "seq_len", "threads", "eval_seconds", "load_seconds", "window_ppl")}

data = {k: load(v) for k, v in RUNS.items()}
out = {"schema": "qwen3_int8_ppl_pilot_v1", "corpus": "accuracy/corpus_v1.txt", "results": {}}
for suffix in ("s512", "s128"):
    a = data["fp32_" + suffix]
    b = data["int8_" + suffix]
    out["results"][suffix] = {
        "seq_len": a["seq_len"],
        "fp32": compact(a),
        "int8_block64": compact(b),
        "delta_ppl": b["ppl"] - a["ppl"],
        "delta_pct": (b["ppl"] / a["ppl"] - 1.0) * 100.0,
    }
out["caveats"] = [
    "Single self-authored 348-token mixed Chinese/English technical corpus; not a benchmark suite.",
    "Non-overlapping windows; first token of each window is not predicted.",
    "Only PPL measured; task accuracy and generation samples are not yet run.",
    "Actual int8 asset is block_size=64 minmax (not int8g32/int8g128).",
    "eval_seconds includes shared log-softmax over the vocabulary for every predicted token; not a pure model speed measurement.",
]
an = ROOT / "results" / "v2" / "analysis"
an.mkdir(parents=True, exist_ok=True)
(an / "qwen3-int8-ppl-pilot.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

lines = [
    "# qwen3_0.6b fp32 vs int8 · PPL pilot（2026-12-23）",
    "",
    "模型：`qwen3_0.6b`（fp32）与 `qwen3_0.6b_int8`（model.json：decoder weight_block_quant, bits=8, block_size=64, method=minmax）。",
    "语料：`accuracy/corpus_v1.txt`（自撰中英混合技术文本，348 tokens）。运行时：ncnn_llm（本地 commit f2f29e4 + `accuracy/ncnn_llm_ppl.patch` 的 all-position logits 辅助），CPU，threads=8，无 GPU 负载。",
    "口径：一次全序列前向取 logits [151936, L]，对每个窗口位置 0..L-2 预测下一 token；双精度 log-softmax 累加 NLL；非重叠窗口，每窗首个 token 不计分。",
    "",
    "| seq_len | 模型 | PPL | NLL sum | predicted tokens | windows | eval s |",
    "|---:|---|---:|---:|---:|---:|---:|",
]
for suffix in ("s512", "s128"):
    r = out["results"][suffix]
    for label, key in (("fp32", "fp32"), ("int8_block64", "int8_block64")):
        j = r[key]
        lines.append("| %d | %s | %.6f | %.6f | %d | %d | %.3f |" % (j["seq_len"], label, j["ppl"], j["nll_sum"], j["predicted_tokens"], j["windows"], j["eval_seconds"]))
    lines.append("| %d | Δ(int8−fp32) | **%+.6f (%+.3f%%)** | — | — | — | — |" % (r["seq_len"], r["delta_ppl"], r["delta_pct"]))
lines += [
    "",
    "## 逐窗口 PPL（seq_len=128，3 窗口）",
    "",
    "| 窗口 | fp32 | int8 | 差值（int8−fp32） |",
    "|---:|---:|---:|---:|",
]
for i, (a, b) in enumerate(zip(data["fp32_s128"]["window_ppl"], data["int8_s128"]["window_ppl"])):
    lines.append("| %d | %.4f | %.4f | %+.2f (%+.2f%%) |" % (i + 1, a, b, b - a, (b / a - 1) * 100))
lines += [
    "",
    "## 解读与边界",
    "",
    "- seq_len=512（单窗、347 个预测 token）：fp32 PPL 68.833029，int8 PPL 69.207260，int8 相对高 **+0.5437%**（NLL/token 4.231684 → 4.237106）。",
    "- seq_len=128（3 窗、345 个预测 token）：fp32 PPL 93.375107，int8 PPL 93.289075，int8 相对低 **−0.0921%**；逐窗口差值符号翻转（+1.60%、+0.87%、−3.70%）。",
    "- 绝对 PPL 对上下文窗口非常敏感（同一语料 68.8 vs 93.4），因此跨不同 seq_len 的绝对 PPL 不可混比；同一 seq_len 下两模型预测的 token 数相同。",
    "- 这份小语料上 int8 的 PPL 退化很小且方向不一致；**不能据此宣称量化无损，也不能宣称显著退化**。需要更大/多领域语料、任务准确率与生成样例后才能给结论。",
    "- `eval_seconds` 包含所有预测位置对 151936 词表做 log-softmax 的公共开销，只作同一评估流程下的耗时参考，不是纯推理速度。",
]
(an / "qwen3-int8-ppl-pilot.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("wrote", an / "qwen3-int8-ppl-pilot.json", an / "qwen3-int8-ppl-pilot.md")
