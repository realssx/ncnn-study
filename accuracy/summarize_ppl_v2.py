#!/usr/bin/env python3
"""Summarize qwen3 fp32 vs int8 PPL on larger multi-domain corpus_v2 (738 tokens)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = {
    "fp32_s512": "20261223-ppl-qwen3-fp32-v2",
    "int8_s512": "20261223-ppl-qwen3-int8-v2",
    "fp32_s256": "20261223-ppl-qwen3-fp32-v2-s256",
    "int8_s256": "20261223-ppl-qwen3-int8-v2-s256",
}

def load(rid):
    return json.loads((ROOT / "results" / "v2" / rid / "ppl_result.json").read_text(encoding="utf-8"))

data = {k: load(v) for k, v in RUNS.items()}
out = {"schema": "qwen3_int8_ppl_v2_pilot", "corpus": "accuracy/corpus_v2.txt", "results": {}}
for suffix in ("s512", "s256"):
    a, b = data["fp32_" + suffix], data["int8_" + suffix]
    if a["total_tokens"] != b["total_tokens"] or a["predicted_tokens"] != b["predicted_tokens"]:
        raise SystemExit("token count mismatch")
    out["results"][suffix] = {
        "seq_len": a["seq_len"], "total_tokens": a["total_tokens"], "predicted_tokens": a["predicted_tokens"], "windows": a["windows"],
        "fp32": {"ppl": a["ppl"], "nll_sum": a["nll_sum"], "eval_seconds": a["eval_seconds"], "window_ppl": a["window_ppl"]},
        "int8_block64": {"ppl": b["ppl"], "nll_sum": b["nll_sum"], "eval_seconds": b["eval_seconds"], "window_ppl": b["window_ppl"]},
        "delta_ppl": b["ppl"] - a["ppl"], "delta_pct": (b["ppl"] / a["ppl"] - 1.0) * 100.0,
        "window_pairs": [{"fp32": x, "int8": y, "delta": y - x, "delta_pct": (y / x - 1) * 100.0} for x, y in zip(a["window_ppl"], b["window_ppl"])],
    }
out["caveats"] = [
    "corpus_v2 is a self-authored multi-domain 738-token technical text, larger than v1's 348 tokens, but still not a standardized benchmark.",
    "Only PPL; task accuracy/generation on v2 not run. Window counts are small (2 at seq512, 3 at seq256).",
    "Magnitude ~0.9% overall is small; consistency across v2 windows is evidence of a small degradation, not proof for all data/models.",
    "eval_seconds includes shared log-softmax over vocabulary; not pure model speed.",
]
an = ROOT / "results" / "v2" / "analysis"
(an / "qwen3-int8-ppl-v2-pilot.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
lines = [
    "# qwen3_0.6b fp32 vs int8 · 更大语料 corpus_v2 的 PPL 复测（2026-12-23）",
    "",
    "语料：`accuracy/corpus_v2.txt` 自撰跨领域技术文本（计算史/体系结构/浮点与量化/工程经济/中文科普），**738 tokens**；模型 fp32 vs int8_block64（同前）；CPU threads=8；非重叠窗，每窗首 token 不预测，双精度 log-softmax。",
    "",
    "| seq_len | 模型 | PPL | NLL sum | 预测tokens | 窗口数 | eval s |",
    "|---:|---|---:|---:|---:|---:|---:|",
]
for suffix in ("s512", "s256"):
    r = out["results"][suffix]
    for label, key in (("fp32", "fp32"), ("int8_block64", "int8_block64")):
        j = r[key]
        lines.append("| %d | %s | %.6f | %.6f | %d | %d | %.3f |" % (r["seq_len"], label, j["ppl"], j["nll_sum"], r["predicted_tokens"], r["windows"], j["eval_seconds"]))
    lines.append("| %d | Δ(int8−fp32) | **%+.6f (%+.4f%%)** | — | — | — | — |" % (r["seq_len"], r["delta_ppl"], r["delta_pct"]))
lines += ["", "## 逐窗口", ""]
for suffix in ("s512", "s256"):
    r = out["results"][suffix]
    lines += ["seq_len=%d：" % r["seq_len"], "", "| 窗口 | fp32 | int8 | Δ | Δ% |", "|---:|---:|---:|---:|---:|"]
    for i, w in enumerate(r["window_pairs"], 1):
        lines.append("| %d | %.4f | %.4f | %+.4f | %+.3f%% |" % (i, w["fp32"], w["int8"], w["delta"], w["delta_pct"]))
    lines.append("")
lines += [
    "## 观察与边界",
    "",
    "- seq_len=512（2窗，predicted 736）：fp32 PPL **48.706732** → int8 **49.166922**，+0.460190（**+0.9448%**）；两窗均同向略高（+1.21%、+0.35%）。",
    "- seq_len=256（3窗，predicted 735）：fp32 PPL **51.804329** → int8 **52.255171**，+0.450842（**+0.8703%**）；三窗全部略高（+1.81%、+0.40%、+0.35%）。",
    "- 对比 corpus_v1（348 tokens）：512 +0.5437%、128 −0.0921% 方向翻转；v2 更大/多窗口则方向一致、幅度约 +0.9%。说明**小语料下单次PPL可能噪声主导；更大的自撰语料显示 int8 有很小但一致的PPL代价**，仍不是“无损”，也不是显著崩塌。",
    "- 仍只有一份自撰语料、窗口数仅2–3、未做任务准确率/生成样例/重复采样；幅度很小，不能外推到其他模型/数据/硬件。`eval_seconds` 含共同 log-softmax 开销，不是纯速度。",
    "",
    "原始 run：`results/v2/20261223-ppl-qwen3-{fp32,int8}-v2`（seq512）、`...-v2-s256`（seq256）。",
]
(an / "qwen3-int8-ppl-v2-pilot.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(json.dumps({k: {"fp32": out["results"][k]["fp32"]["ppl"], "int8": out["results"][k]["int8_block64"]["ppl"], "delta_pct": out["results"][k]["delta_pct"]} for k in ("s512", "s256")}, ensure_ascii=False))
