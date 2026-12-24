#!/usr/bin/env python3
"""Snapshot verification for nninsight (2026-12-23).

Recomputes key facts from committed run artifacts/summary JSON and asserts they still hold.
Exit code 0 = all checks passed; nonzero = stale/corrupted/mismatched evidence.
"""
import csv
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AN = ROOT / "results" / "v2" / "analysis"
passed = 0
failed = []


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def check(cond, label, detail=""):
    global passed
    if cond:
        passed += 1
    else:
        failed.append(label + (": " + str(detail) if detail else ""))


def close(a, b, tol=1e-4):
    return abs(float(a) - float(b)) <= tol


# 1. vgg16 cold vs steady
vgg = load(AN / "vgg16-vk-thermal-comparison.json")
c, s = vgg["cold"], vgg["steady"]
check(c["n"] == 5 and s["n"] == 5, "vgg16 n=5/5", (c["n"], s["n"]))
check(close(c["mean_ms"], 2.77392), "vgg16 cold mean 2.77392", c["mean_ms"])
check(close(s["mean_ms"], 3.17942), "vgg16 steady mean 3.17942", s["mean_ms"])
check(close(vgg["difference"]["ms"], 0.40550, 2e-5), "vgg16 diff ms +0.40550", vgg["difference"])
check(close(vgg["difference"]["pct"], 14.62, 0.01), "vgg16 diff pct +14.62%", vgg["difference"])
check(close(c["cv_pct"], 2.19, 0.012) and close(s["cv_pct"], 5.84, 0.012), "vgg16 CV 2.19%/5.84%", (c["cv_pct"], s["cv_pct"]))
check(s["min_ms"] > c["max_ms"], "vgg16 sample separation steady_min > cold_max", (s["min_ms"], c["max_ms"]))
check(close(c["p50_mean_ms"], 2.7418, 1e-4) and close(s["p50_mean_ms"], 3.128, 1e-4), "vgg16 run p50 means", (c["p50_mean_ms"], s["p50_mean_ms"]))
steady20 = [r.get("telemetry", {}).get("first_0x20_t_s") for r in vgg["steady_runs"]]
cold20 = [r.get("telemetry", {}).get("first_0x20_t_s") for r in vgg["cold_runs"]]
check(all(x is not None for x in steady20), "vgg16 steady 5/5 have first_0x20", steady20)
check(all(x is None for x in cold20), "vgg16 cold no 0x20", cold20)
st_temps = [float(r["telemetry"]["gpu_temp_c_last60_mean"]) for r in vgg["steady_runs"]]
check(min(st_temps) > 86.2 and max(st_temps) < 86.9, "vgg16 steady last60 temps 86.2-86.9", (min(st_temps), max(st_temps)))
check(all(81.0 < float(x) < 110.0 for x in steady20), "vgg16 first 0x20 in 81-109s", steady20)

# 2. resnet18 fp32 complete 5+5 + int8 5+5
rs = load(AN / "resnet18-vk-thermal-comparison.json")
rc, rsn = rs["cold"], rs["steady"]
check(rc["n"] == 5 and rsn["n"] == 5, "resnet18 fp32 complete n=5/5", (rc["n"], rsn["n"]))
check(close(rc["mean_ms"], 1.07910, 1e-4) and close(rsn["mean_ms"], 1.21542, 1e-4), "resnet18 fp32 means", (rc["mean_ms"], rsn["mean_ms"]))
check(close((rsn["mean_ms"] / rc["mean_ms"] - 1) * 100, 12.6327, 0.01), "resnet18 fp32 mean delta +12.63%", (rsn["mean_ms"] / rc["mean_ms"] - 1) * 100)
check(close(rc["cv_pct"], 5.52, 0.02) and close(rsn["cv_pct"], 7.06, 0.02), "resnet18 fp32 CV 5.52%/7.06%", (rc["cv_pct"], rsn["cv_pct"]))
check(close(rc["p50_mean_ms"], 0.994, 1e-3) and close(rsn["p50_mean_ms"], 1.138, 1e-3), "resnet18 fp32 p50 means", (rc["p50_mean_ms"], rsn["p50_mean_ms"]))
check(rsn["min_ms"] < rc["max_ms"], "resnet18 fp32 5+5 overlap (no full separation)", (rsn["min_ms"], rc["max_ms"]))
check(all(r.get("telemetry", {}).get("first_0x20_t_s") is None for r in rs["steady_runs"]), "resnet18 steady has no 0x20")
check(max(float(r["telemetry"]["gpu_temp_c_last60_mean"]) for r in rs["steady_runs"]) < 85.0, "resnet18 steady temp <85C")
check(max(float(r["summary"]["max_ms"]) for r in rs["steady_runs"]) > 100.0, "resnet18 residual outlier max_ms >100")
ri = load(AN / "resnet18-int8-vk-thermal-comparison.json")
ric, ris = ri["cold"], ri["steady"]
check(ric["n"] == 5 and ris["n"] == 5, "resnet18 int8 complete n=5/5", (ric["n"], ris["n"]))
check(close(ric["mean_ms"], 1.28628, 1e-4) and close(ris["mean_ms"], 1.40442, 1e-4), "resnet18 int8 means", (ric["mean_ms"], ris["mean_ms"]))
check(close(ric["sd_ms"], 0.02928, 1e-4) and close(ris["sd_ms"], 0.00827, 1e-4), "resnet18 int8 SD", (ric["sd_ms"], ris["sd_ms"]))
check(close((ris["mean_ms"] / ric["mean_ms"] - 1) * 100, 9.1846, 0.01), "resnet18 int8 delta +9.18%", (ris["mean_ms"] / ric["mean_ms"] - 1) * 100)
check(close(ric["p50_mean_ms"], 1.2064, 1e-3) and close(ris["p50_mean_ms"], 1.3248, 1e-3), "resnet18 int8 p50 means", (ric["p50_mean_ms"], ris["p50_mean_ms"]))
check(all(r.get("telemetry", {}).get("first_0x20_t_s") is None for r in ri["steady_runs"]), "resnet18 int8 steady has no 0x20")
check(ris["mean_ms"] > rsn["mean_ms"] * 1.15, "resnet18 int8 slower than fp32 (no speedup)")

# 3. CPU repeatability
def repeat_stats(name):
    rows = list(csv.DictReader((AN / name).open(newline="", encoding="utf-8")))
    cv = [float(r["cv_pct"]) for r in rows]
    return len(cv), min(cv), statistics.median(cv), max(cv), sum(x > 5 for x in cv), sum(x > 10 for x in cv)

r2 = repeat_stats("cpu-baseline-t8-l2-repeatability.csv")
r10 = repeat_stats("cpu-baseline-t8-loop10-repeatability.csv")
check(r2[0] == 35 and r10[0] == 35, "CPU repeat 35 models each", (r2[0], r10[0]))
check(close(r2[2], 6.51, 0.02) and close(r2[3], 25.22, 0.02), "loop2 CV median/max", r2)
check(r2[4] == 24 and r2[5] == 9, "loop2 >5%=24 & >10%=9", r2)
check(close(r10[2], 4.68, 0.02) and close(r10[3], 9.82, 0.02), "loop10 CV median/max", r10)
check(r10[4] == 15 and r10[5] == 0, "loop10 >5%=15 & >10%=0", r10)

# 4. profiling summaries
for model, exp_layers, exp_sum, exp_e2e, exp_cov, top in [
    ("resnet18", 49, 13.46, 16.2134, 83.0, "conv1"),
    ("vgg16", 22, 88.01, 89.6426, 98.2, "conv1_2"),
]:
    p = load(AN / ("profiling-%s-cpu" % model) / "profile_summary.json")
    check(p["layers_per_iteration"] == [exp_layers], model + " layers per iter", p["layers_per_iteration"])
    check(p["measured_iterations"] == 5, model + " measured iterations 5", p["measured_iterations"])
    check(close(p["layer_sum_median_ms"], exp_sum, 0.011), model + " layer sum", p["layer_sum_median_ms"])
    check(close(p["e2e_mean_ms"], exp_e2e, 0.002), model + " e2e", p["e2e_mean_ms"])
    check(close(p["layer_sum_over_e2e_mean_pct"], exp_cov, 0.11), model + " coverage", p["layer_sum_over_e2e_mean_pct"])
    check(p["top10"][0]["name"] == top, model + " top layer", p["top10"][0]["name"])
check((AN / ".." / "20261223-prof-resnet18-vulkan" / "REJECTED.md").exists(), "Vulkan profiling run has REJECTED.md")
# Valid Vulkan retest (2026-12-24, cool idle start; warmup5/loops7; r2 primary)
for model, exp_layers, exp_sum, exp_e2e, exp_p50, exp_cov, top in [
    ("resnet18", 49, 0.72139, 1.4673, 1.4650, 49.16, "res5b_branch2a"),
    ("vgg16", 22, 2.46846, 3.0847, 3.0940, 80.02, "fc6"),
]:
    vk = load(AN / ("profiling-%s-vulkan-r2" % model) / "profile_summary.json")
    check(vk["layers_per_iteration"] == [exp_layers], "Vulkan-r2 " + model + " layers per iter", vk["layers_per_iteration"])
    check(vk["measured_iterations"] == 7 and vk["iterations_detected"] == 12, "Vulkan-r2 " + model + " warmup5/loops7 blocks", (vk["iterations_detected"], vk["measured_iterations"]))
    check(close(vk["layer_sum_median_ms"], exp_sum, 0.00002), "Vulkan-r2 " + model + " layer sum", vk["layer_sum_median_ms"])
    check(close(vk["e2e_mean_ms"], exp_e2e, 0.0002) and close(vk["e2e_p50_ms"], exp_p50, 0.0002), "Vulkan-r2 " + model + " e2e mean/p50", (vk["e2e_mean_ms"], vk["e2e_p50_ms"]))
    check(close(vk["layer_sum_over_e2e_mean_pct"], exp_cov, 0.02), "Vulkan-r2 " + model + " coverage", vk["layer_sum_over_e2e_mean_pct"])
    check(vk["top10"][0]["name"] == top, "Vulkan-r2 " + model + " top layer", vk["top10"][0]["name"])
vk_r1 = load(AN / "profiling-vgg16-vulkan" / "profile_summary.json")
check(vk_r1["e2e_mean_ms"] > 6.0 and close(vk_r1["e2e_p50_ms"], 3.09, 0.005), "Vulkan vgg16 r1 host-side long-tail mean>6 p50~3.09", (vk_r1["e2e_mean_ms"], vk_r1["e2e_p50_ms"]))
check(close(vk_r1["layer_sum_median_ms"], 2.50304, 0.00002), "Vulkan vgg16 r1 layer sum stable", vk_r1["layer_sum_median_ms"])
check(vk_r1["top10"][0]["name"] == "fc6", "Vulkan vgg16 r1 top fc6")
for runid in ("20261224-prof-resnet18-vulkan-r2", "20261224-prof-vgg16-vulkan-r2"):
    mm = load(ROOT / "results" / "v2" / runid / "manifest.json")
    check(mm.get("exit_code") == 0 and mm.get("safety", {}).get("aborted") in (False, None), "Vulkan valid run " + runid + " exit0/no abort")
    first = (mm.get("telemetry") or {}).get("first_sample") or {}
    first_t = first.get("gpu_temp_c") if isinstance(first, dict) else None
    check(first_t is not None and float(first_t) <= 62.0 and float(mm["telemetry"].get("temp_c_max", 99)) <= 64.0, "Vulkan valid run " + runid + " cool start/peak", (first_t, mm["telemetry"].get("temp_c_max")))

# 5. PPL v1 and v2
qp = load(AN / "qwen3-int8-ppl-pilot.json")
qp2 = load(AN / "qwen3-int8-ppl-v2-pilot.json")
v1 = qp["results"]
v2 = qp2["results"]
check(close(v1["s512"]["fp32"]["ppl"], 68.833029, 1e-6) and close(v1["s512"]["int8_block64"]["ppl"], 69.207260, 1e-6), "PPL v1 s512 values", v1["s512"])
check(v1["s512"]["delta_ppl"] > 0 and v1["s128"]["delta_ppl"] < 0, "PPL v1 direction flip", (v1["s512"]["delta_ppl"], v1["s128"]["delta_ppl"]))
check(close(v1["s512"]["delta_pct"], 0.543679, 1e-4) and close(v1["s128"]["delta_pct"], -0.092136, 1e-4), "PPL v1 deltas", (v1["s512"]["delta_pct"], v1["s128"]["delta_pct"]))
check(v2["s512"]["total_tokens"] == 738 and v2["s512"]["windows"] == 2 and v2["s256"]["windows"] == 3, "PPL v2 tokens/windows", v2["s512"])
check(close(v2["s512"]["delta_pct"], 0.944818, 1e-4) and close(v2["s256"]["delta_pct"], 0.870279, 1e-4), "PPL v2 deltas", (v2["s512"]["delta_pct"], v2["s256"]["delta_pct"]))
for suffix in ("s512", "s256"):
    r = v2[suffix]
    check(all(y["int8"] > y["fp32"] for y in r["window_pairs"]), "PPL v2 %s all windows int8>fp32" % suffix, r["window_pairs"])
check(close(v2["s512"]["fp32"]["ppl"], 48.706732, 1e-6) and close(v2["s512"]["int8_block64"]["ppl"], 49.166922, 1e-6), "PPL v2 s512 values", v2["s512"])
check(close(v2["s256"]["fp32"]["ppl"], 51.804329, 1e-6) and close(v2["s256"]["int8_block64"]["ppl"], 52.255171, 1e-6), "PPL v2 s256 values", v2["s256"])

# 6. task accuracy + generation
qt = load(AN / "qwen3-task-accuracy-v2-pilot.json")
check(qt["sets"]["v1"]["fp32"]["correct"] == 13 and qt["sets"]["v1"]["int8_block64"]["correct"] == 15, "task v1 13 vs 15", qt["sets"]["v1"])
check(qt["sets"]["v2"]["fp32"]["correct"] == 13 and qt["sets"]["v2"]["int8_block64"]["correct"] == 12, "task v2 13 vs 12 direction flip", qt["sets"]["v2"])
cb = qt["combined_40"]
check(cb["fp32"]["correct"] == 26 and cb["int8_block64"]["correct"] == 27 and cb["task_count"] == 40, "task combined 26/40 vs 27/40", cb)
check(close(cb["delta_accuracy_pp"], 2.5, 1e-9) and close(cb["paired"]["mcnemar_exact_two_sided_p"], 1.0, 1e-9), "task combined +2.5pp p=1.0", cb["paired"])
qg = load(AN / "qwen3-generation-pilot.json")
check([x["exact_answer_match"] for x in qg["samples"]] == [True, True, False], "generation first2 match, third differs", [x["exact_answer_match"] for x in qg["samples"]])

# 7. evidence/advisor/report
ev = load(ROOT / "evidence" / "evidence_pack_v1.json")
cands = {x["id"]: x for x in ev["candidates"]}
check(len(cands) == 8, "evidence pack 8 candidates", len(cands))
check(cands["vgg16/vulkan/fp32/t8"]["status"] == "valid" and cands["vgg16/vulkan/fp32/t8"]["steady"]["n_runs"] == 5, "evidence vgg16 valid n5")
check(cands["resnet18/vulkan/fp32/t8"]["status"] == "valid" and cands["resnet18/vulkan/fp32/t8"]["steady"]["n_runs"] == 5, "evidence resnet18 fp32 valid n5")
check(cands["resnet18/vulkan/int8/t8"]["status"] == "valid" and cands["resnet18/vulkan/int8/t8"]["steady"]["n_runs"] == 5, "evidence resnet18 int8 valid n5")
qi = cands["qwen3_0.6b/cpu/int8_block64/t8"]
check(qi["status"] == "pending" and close(qi["accuracy"]["delta_pct"], 0.944818, 1e-4), "evidence qwen int8 pending & PPL delta v2", qi["accuracy"]["delta_pct"])
check(qi["accuracy"]["task_accuracy"]["correct"] == 27 and qi["accuracy"]["task_accuracy"]["total"] == 40, "evidence qwen int8 task 27/40", qi["accuracy"]["task_accuracy"])
excluded = {x["run_id"]: x for x in ev["ingest_audit"]["steady"] if not x.get("included")}
check("20261223-resnet18-vk-steady-r2" in excluded and "20261223-resnet18-vk-steady-r3" in excluded, "ingest excludes resnet18 72/74C steady runs", list(excluded))
check(not any("prof" in x for x in excluded), "ingest does not flag profile runs as steady exclusions")
adv_v = load(AN / "advisor_demo_vgg16_real.json")
adv_q = load(AN / "advisor_demo_qwen3_real.json")
adv_r18 = load(AN / "advisor_demo_resnet18_fp32_vs_int8_real.json")
check(adv_v["status"] == "single_valid_option_only" and adv_v["recommended"] is None, "advisor vgg16 single_valid no rec", adv_v["status"])
check(adv_q["status"] == "insufficient_evidence" and adv_q["recommended"] is None, "advisor qwen insufficient no rec", adv_q["status"])
check(adv_r18["status"] == "recommendation_available" and adv_r18["recommended"] == "resnet18/vulkan/fp32/t8", "advisor real resnet18 recommendation fp32", adv_r18.get("recommended"))
check({x["id"] for x in adv_r18["frontier"]} == {"resnet18/vulkan/fp32/t8", "resnet18/vulkan/int8/t8"}, "advisor real resnet18 frontier two valid candidates")
check(any("accuracy_not_measured" in w for w in adv_r18.get("evidence_warnings", [])), "advisor real resnet18 performance/thermal-only warning", adv_r18.get("evidence_warnings"))
sens = load(AN / "advisor_sensitivity_resnet18_real.json")
check(all(v["recommended"] == "resnet18/vulkan/fp32/t8" for v in sens["preset_preferences"].values()), "advisor real sensitivity all preset prefs pick fp32")
check(close(sens["weight_analysis"]["fp32_wins_if_latency_weight_share_gt"], 0.124155, 0.0001), "advisor real sensitivity flip threshold ~12.4%", sens["weight_analysis"]["fp32_wins_if_latency_weight_share_gt"])
check(sens["temp_max_sweep"]["83.0"]["status"] == "single_valid_option_only" and sens["temp_max_sweep"]["83.0"]["recommended"] is None, "sensitivity temp83 only int8 feasible -> no comparison")
check(sens["temp_max_sweep"]["84.6"]["recommended"] == "resnet18/vulkan/fp32/t8", "sensitivity temp84.6 both feasible -> fp32")
check(sens["latency_max_sweep"]["1.2"]["status"] == "single_valid_option_only" and sens["latency_max_sweep"]["1.2"]["recommended"] is None, "sensitivity lat1.2 only fp32 feasible -> no comparison")
check(sens["latency_max_sweep"]["1.4"]["recommended"] == "resnet18/vulkan/fp32/t8", "sensitivity lat1.4 -> fp32")
stat = load(AN / "thermal_permutation_bootstrap.json")
sv, sf, si = stat["vgg16 Vulkan fp32"], stat["resnet18 Vulkan fp32"], stat["resnet18 Vulkan int8"]
check(close(sv["exact_perm_two_sided_p"], 0.0079365, 1e-6) and close(sf["exact_perm_two_sided_p"], 0.031746, 1e-5) and close(si["exact_perm_two_sided_p"], 0.0079365, 1e-6), "permutation two-sided p values", (sv["exact_perm_two_sided_p"], sf["exact_perm_two_sided_p"], si["exact_perm_two_sided_p"]))
check(all(x["exact_perm_splits"] == 252 and x["bootstrap_draws"] == 20000 for x in (sv, sf, si)), "permutation252/bootstrap20000")
check(close(sv["diff_ms"], 0.40550, 1e-4) and close(sv["bootstrap_diff_pct_ci95"][0], 8.96, 0.02) and close(sv["bootstrap_diff_pct_ci95"][1], 19.96, 0.02), "vgg16 bootstrap % CI", sv["bootstrap_diff_pct_ci95"])
check(close(sf["diff_ms"], 0.13632, 1e-4) and close(sf["bootstrap_diff_pct_ci95"][0], 5.25, 0.02) and close(sf["bootstrap_diff_pct_ci95"][1], 20.12, 0.02), "resnet18 fp32 bootstrap % CI", sf["bootstrap_diff_pct_ci95"])
check(close(si["diff_ms"], 0.11814, 1e-4) and close(si["bootstrap_diff_pct_ci95"][0], 7.18, 0.02) and close(si["bootstrap_diff_pct_ci95"][1], 10.78, 0.02), "resnet18 int8 bootstrap % CI", si["bootstrap_diff_pct_ci95"])
check(all(x["bootstrap_diff_ms_ci95"][0] > 0 for x in (sv, sf, si)), "all bootstrap diff lower CI >0")
html = (AN / "nninsight_report.html").read_text(encoding="utf-8")
for needle in ("+14.62%", "3.17942", "48.706732", "49.166922", "26/40", "27/40", "single_valid_option_only", "insufficient_evidence", "1.21542", "1.40442", "1.28628", "accuracy_not_measured_for_compared_precisions", "<svg"):
    check(needle in html, "report contains " + needle)
check(html.count("<table") == 13, "report has 13 tables", html.count("<table"))
check("小样本统计辅助" in html and "0.0317" in html and "%.4f" not in html, "report permutation/bootstrap stats rendered (no literal placeholders)")
cs, cc = stat["resnet18 int8 - fp32 (steady)"], stat["resnet18 int8 - fp32 (cold)"]
check(close(cs["diff_ms"], 0.189, 1e-5) and close(cc["diff_ms"], 0.20718, 1e-5) and close(cs["exact_perm_two_sided_p"], 0.0079365, 1e-6) and "0.18900" in html and "15.55%" in html, "cross-config int8-fp32 contrast stats rendered")

print("verify_results snapshot 2026-12-23 + 2026-12-24 Vulkan profiling: %d checks passed, %d failed" % (passed, len(failed)))
if failed:
    for f in failed:
        print("  FAIL:", f)
    sys.exit(1)
print("ALL CHECKS PASSED")
