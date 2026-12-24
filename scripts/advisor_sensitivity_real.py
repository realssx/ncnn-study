"""Real-evidence sensitivity analysis for resnet18 Vulkan fp32 vs int8.

No synthetic candidates: reads the committed evidence pack and calls the same
advise() API as the CLI/demo. Writes JSON + Markdown next to the other analysis
artifacts. Only performance/thermal evidence exists for resnet18 accuracy.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nninsight.advisor import WEIGHTS, advise


ROOT = Path(__file__).resolve().parents[1]
PREFIX = ROOT / "results" / "v2" / "analysis" / "advisor_sensitivity_resnet18_real"


def brief(result):
    return {
        "status": result["status"],
        "recommended": result["recommended"],
        "frontier": [
            {k: x.get(k) for k in ("id", "precision", "latency_ms", "peak_temp_c", "accuracy_delta_pct", "utility_score")}
            for x in result["frontier"]
        ],
        "pending_or_insufficient": [x["id"] for x in result["pending_or_insufficient"]],
        "excluded": result.get("excluded", []),
        "evidence_warnings": result.get("evidence_warnings", []),
        "request": result.get("request"),
    }


def run(ev, **kwargs):
    return brief(advise(ev, **kwargs))


def main():
    ev = json.loads((ROOT / "evidence" / "evidence_pack_v1.json").read_text(encoding="utf-8"))
    base = dict(model="resnet18", latency_max_ms=2.0, temp_max_c=86.0, min_runs=5)
    prefs = {}
    for p in WEIGHTS:
        prefs[p] = run(ev, **base, preference=p)
    temp_sweep = {}
    for t in (82.8, 83.0, 84.0, 84.6, 86.0):
        r = run(ev, model="resnet18", latency_max_ms=2.0, temp_max_c=t, min_runs=5, preference="balanced")
        temp_sweep[str(t)] = r
    lat_sweep = {}
    for l in (1.10, 1.20, 1.40, 1.60, 2.0):
        r = run(ev, model="resnet18", latency_max_ms=l, temp_max_c=86.0, min_runs=5, preference="balanced")
        lat_sweep[str(l)] = r

    # Effective weights: accuracy is missing for both shown candidates, so it
    # contributes no score. With latency/thermal normalized by frontier maxima,
    # derive the exact latency-weight share below which fp32 loses to int8.
    b = prefs["balanced"]
    f = {x["id"]: x for x in b["frontier"]}
    fp = next(v for k, v in f.items() if k.endswith("/fp32/t8"))
    it = next(v for k, v in f.items() if k.endswith("/int8/t8"))
    lat_f, lat_i = float(fp["latency_ms"]), float(it["latency_ms"])
    tmp_f, tmp_i = float(fp["peak_temp_c"]), float(it["peak_temp_c"])
    # normalized to frontier maxima
    lf, li = lat_f / max(lat_f, lat_i), lat_i / max(lat_f, lat_i)
    tf, ti = tmp_f / max(tmp_f, tmp_i), tmp_i / max(tmp_f, tmp_i)
    # fp32 score - int8 score = wL*(lf-li) + (1-wL)*(tf-ti) = 0
    denom = (lf - li) - (tf - ti)
    w_lat_flip = (ti - tf) / denom if denom else None

    out = {
        "description": "Real-evidence sensitivity for resnet18 Vulkan fp32 vs int8; no resnet accuracy measured, so scores are latency/thermal only.",
        "baseline_constraints": {"latency_max_ms": 2.0, "temp_max_c": 86.0, "min_runs": 5},
        "preset_preferences": prefs,
        "temp_max_sweep": temp_sweep,
        "latency_max_sweep": lat_sweep,
        "weight_analysis": {
            "assumption": "accuracy_delta_pct is None for both; normalized latency/temperature by frontier maxima; w_thermal=1-w_latency",
            "fp32_latency_ms": lat_f, "int8_latency_ms": lat_i,
            "fp32_peak_temp_c": tmp_f, "int8_peak_temp_c": tmp_i,
            "normalized": {"fp32_lat": lf, "int8_lat": li, "fp32_temp": tf, "int8_temp": ti},
            "fp32_wins_if_latency_weight_share_gt": w_lat_flip,
            "interpretation": "fp32 wins for any latency weight share above this threshold (less than full thermal-only); all four preset preferences pick fp32.",
        },
    }
    PREFIX.with_suffix(".json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = ["# resnet18 Vulkan fp32 vs int8：真实advisor敏感性分析（2026-12-24）", "",
             "数据：`evidence/evidence_pack_v1.json`，两者均 valid n=5；resnet18 任务精度未测，所以仅比较性能/热行为。", "",
             "## 1. 四种预设偏好（lat≤2ms、temp≤86°C、n≥5）", "",
             "| 偏好 | 权重(lat/thermal/acc) | status | recommended | fp32 p50 ms / peak °C / score | int8 p50 ms / peak °C / score |",
             "|---|---|---|---|---|---|"]
    for p, r in prefs.items():
        w = WEIGHTS[p]
        fr = {x["id"].split("/")[-2]: x for x in r["frontier"]}
        def fmt(x):
            if not x: return "—"
            return "%.4f / %.2f / %.4f" % (x["latency_ms"], x["peak_temp_c"], x["utility_score"])
        lines.append("| %s | %.2f/%.2f/%.2f | %s | %s | %s | %s |" % (p, w["latency"], w["thermal"], w["accuracy"], r["status"], r["recommended"], fmt(fr.get("fp32")), fmt(fr.get("int8"))))
    lines += ["", "## 2. 温度上限敏感性（balanced，lat≤2ms）", "",
              "| temp_max °C | status | recommended | feasible frontier |",
              "|---:|---|---|---|"]
    for t, r in temp_sweep.items():
        lines.append("| %s | %s | %s | %s |" % (t, r["status"], r["recommended"], ", ".join(x["id"].split("/")[-2] for x in r["frontier"])))
    lines += ["", "## 3. 延迟上限敏感性（balanced，temp≤86°C）", "",
              "| latency_max ms | status | recommended | feasible frontier |",
              "|---:|---|---|---|"]
    for l, r in lat_sweep.items():
        lines.append("| %s | %s | %s | %s |" % (l, r["status"], r["recommended"], ", ".join(x["id"].split("/")[-2] for x in r["frontier"])))
    lines += ["", "## 4. 权重翻转阈值", "",
              "因为两者accuracy都缺失（不参与得分），把latency/thermal按前沿最大值归一后，fp32分数−int8分数=w_lat×(%.6f−%.6f)+(1−w_lat)×(%.6f−%.6f)。" % (lf, li, tf, ti),
              "令其为0：**latency权重份额 w_lat ≈ %.4f（%.1f%%）**时打平；只有latency份额低于此（几乎只看温度，thermal share>约%.1f%%）int8才在效用上胜出。" % (w_lat_flip, w_lat_flip * 100, (1 - w_lat_flip) * 100),
              "四种预设的latency份额按(latency+thermal)归约为：latency %.1f%%、balanced %.1f%%、accurate %.1f%%、cool %.1f%%，均高于阈值 → **四种预设都推荐fp32**。" % tuple(100 * WEIGHTS[p]["latency"] / (WEIGHTS[p]["latency"] + WEIGHTS[p]["thermal"]) for p in ("latency", "balanced", "accurate", "cool")),
              "", "## 5. 约束边界观察", "",
              "- temp_max=82.8 → 两者都超限：insufficient_evidence，无推荐。",
              "- temp_max≈83–84 → 只有int8可行：single_valid_option_only、recommended=null（不把唯一可行包装成比较胜者）。",
              "- temp_max≥84.6 → 两者可行：balanced推荐fp32。",
              "- latency_max=1.10 → 无可行；1.20 → 只有fp32；≥1.40 → 两者可行，balanced推荐fp32。",
              "- 结论：fp32在预设偏好下稳健推荐；int8仅在几乎只按温度的极端偏好，或温度上限卡在int8峰值的窄区间时才成为唯一可行；**accuracy未测，不能称整体最优**。",
              "", "结果JSON：" + str(PREFIX.with_suffix(".json").relative_to(ROOT))]
    PREFIX.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"prefs": {p: (r["status"], r["recommended"]) for p, r in prefs.items()}, "w_lat_flip": w_lat_flip}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
