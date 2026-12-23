#!/usr/bin/env python3
"""Build evidence/evidence_pack_v1.json from actual analysis artifacts."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "results" / "v2" / "analysis"

def load(name):
    return json.loads((A / name).read_text(encoding="utf-8"))

def steady_summary(group, runs):
    temps = [r.get("telemetry", {}).get("gpu_temp_c_last60_mean") for r in runs]
    temps = [float(x) for x in temps if x is not None]
    throttled = sum(1 for r in runs if r.get("telemetry", {}).get("first_0x20_t_s") is not None)
    return {
        "n_runs": int(group.get("n", 0)),
        "mean_ms": float(group["mean_ms"]),
        "p50_ms": float(group["p50_mean_ms"]),
        "sd_ms": float(group["sd_ms"]),
        "cv_pct": float(group["cv_pct"]),
        "peak_temp_c": max(temps) if temps else None,
        "throttled_runs": throttled,
        "total_runs": len(runs),
        "run_ids": [r.get("run_id") for r in runs],
    }

vgg = load("vgg16-vk-thermal-comparison.json")
rs = load("resnet18-vk-thermal-comparison.json")
q = load("qwen3-int8-ppl-pilot.json")
s512 = q["results"]["s512"]
q_fp32 = float(s512["fp32"]["ppl"])
q_int8 = float(s512["int8_block64"]["ppl"])

candidates = [
    {
        "id": "vgg16/vulkan/fp32/t8",
        "model": "vgg16", "backend": "vulkan", "precision": "fp32", "threads": 8,
        "status": "valid",
        "steady": {**steady_summary(vgg["steady"], vgg["steady_runs"]),
                   "source": "results/v2/analysis/vgg16-vk-thermal-comparison.json",
                   "protocol": "v2: 5 cold + 5 steady; steady=warmup120s+measure60s"},
        "accuracy": None,
        "notes": "Only config with 5 valid thermal-steady repeats. Cold mean 2.77392ms vs steady mean 3.17942ms (+14.62%).",
    },
    {
        "id": "vgg16/cpu/fp32/t8", "model": "vgg16", "backend": "cpu", "precision": "fp32", "threads": 8,
        "status": "pending", "steady": None, "accuracy": None,
        "notes": "CPU cold baseline exists (benchmark.csv) but no thermal-steady CPU repeats under protocol; cannot rank.",
    },
    {
        "id": "vgg16/vulkan/int8/t8", "model": "vgg16", "backend": "vulkan", "precision": "int8", "threads": 8,
        "status": "pending", "steady": None, "accuracy": None,
        "notes": "No thermal-steady int8 measurement; accuracy delta unmeasured.",
    },
    {
        "id": "resnet18/vulkan/fp32/t8", "model": "resnet18", "backend": "vulkan", "precision": "fp32", "threads": 8,
        "status": "exploratory",
        "steady": {**steady_summary(rs["steady"], rs["steady_runs"]),
                   "source": "results/v2/analysis/resnet18-vk-thermal-comparison.json",
                   "protocol": "pilot: 3 cold + 3 usable steady (start66C); n<5; one steady has 138ms outlier"},
        "accuracy": None,
        "notes": "No 0x20 in steady runs; mean +13.40% but mechanism unresolved; confounded initial steady runs excluded.",
    },
    {
        "id": "resnet18/cpu/fp32/t8", "model": "resnet18", "backend": "cpu", "precision": "fp32", "threads": 8,
        "status": "pending", "steady": None, "accuracy": None,
        "notes": "No thermal-steady CPU measurement.",
    },
    {
        "id": "qwen3_0.6b/cpu/fp32/t8", "model": "qwen3_0.6b", "backend": "cpu", "precision": "fp32", "threads": 8,
        "status": "pending", "steady": None,
        "accuracy": {"metric": "PPL", "ppl": q_fp32, "reference_ppl": q_fp32, "delta_pct": 0.0,
                     "seq_len": 512, "predicted_tokens": s512["fp32"]["predicted_tokens"], "corpus_tokens": s512["fp32"]["total_tokens"],
                     "evidence_quality": "pilot_small_authored_corpus"},
        "notes": "PPL reference on 348-token authored corpus; no steady-state latency measurement.",
    },
    {
        "id": "qwen3_0.6b/cpu/int8_block64/t8", "model": "qwen3_0.6b", "backend": "cpu", "precision": "int8_block64", "threads": 8,
        "status": "pending", "steady": None,
        "accuracy": {"metric": "PPL", "ppl": q_int8, "reference_ppl": q_fp32, "delta_pct": (q_int8 / q_fp32 - 1.0) * 100.0,
                     "seq_len": 512, "predicted_tokens": s512["int8_block64"]["predicted_tokens"], "corpus_tokens": s512["int8_block64"]["total_tokens"],
                     "evidence_quality": "pilot_small_authored_corpus"},
        "notes": "Actual downloaded int8 model is block_size=64 minmax (not int8g32/int8g128). PPL delta +0.5437% on tiny corpus; no steady-state latency.",
    },
    {
        "id": "qwen3_0.6b/cpu/int8_block64_alt_context", "model": "qwen3_0.6b", "backend": "cpu", "precision": "int8_block64", "threads": 8,
        "status": "pending", "steady": None,
        "accuracy": {"metric": "PPL", "ppl": q["results"]["s128"]["int8_block64"]["ppl"], "reference_ppl": q["results"]["s128"]["fp32"]["ppl"],
                     "delta_pct": q["results"]["s128"]["delta_pct"], "seq_len": 128,
                     "predicted_tokens": q["results"]["s128"]["int8_block64"]["predicted_tokens"], "corpus_tokens": 348,
                     "evidence_quality": "pilot_small_authored_corpus"},
        "notes": "Same small corpus with seq_len=128 (3 windows) for context-sensitivity check. No steady-state latency.",
    },
]
out = {
    "schema": "evidence_pack_v1",
    "generated_from": ["vgg16-vk-thermal-comparison.json", "resnet18-vk-thermal-comparison.json", "qwen3-int8-ppl-pilot.json"],
    "notes": [
        "Candidates with status pending/exploratory require more evidence before ranking.",
        "Only steady-state latency evidence counts for valid candidates; old cold-only baseline is not used.",
        "qwen3 accuracy is PPL only on a small self-authored 348-token corpus, not task accuracy.",
    ],
    "candidates": candidates,
}
out_path = ROOT / "evidence" / "evidence_pack_v1.json"
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print("wrote", out_path, "candidates", len(candidates))
