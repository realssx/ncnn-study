"""Exact permutation + bootstrap statistics for run-level cold/steady means.

Observational unit = one run's window mean (n=5 cold, n=5 steady per config).
Exact two-sided permutation over C(10,5)=252 splits; bootstrap resamples runs
within each phase with replacement (20,000 draws, fixed seed). This is a small
pilot aid, not a substitute for larger/multi-day replication.
"""

from __future__ import annotations

import itertools
import json
import random
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
AN = ROOT / "results" / "v2" / "analysis"
OUT = AN / "thermal_permutation_bootstrap"
CONFIGS = [
    ("vgg16 Vulkan fp32", "vgg16-vk-thermal-comparison.json"),
    ("resnet18 Vulkan fp32", "resnet18-vk-thermal-comparison.json"),
    ("resnet18 Vulkan int8", "resnet18-int8-vk-thermal-comparison.json"),
]


def stats(cold, steady):
    obs = sum(steady) / len(steady) - sum(cold) / len(cold)
    pooled = list(cold) + list(steady)
    n = len(cold)
    vals = []
    for idx in itertools.combinations(range(len(pooled)), n):
        s = set(idx)
        a = [pooled[i] for i in range(len(pooled)) if i in s]
        b = [pooled[i] for i in range(len(pooled)) if i not in s]
        vals.append(sum(b) / len(b) - sum(a) / len(a))
    perm = sum(1 for v in vals if abs(v) >= abs(obs) - 1e-12) / len(vals)
    ge = sum(1 for v in vals if v >= obs - 1e-12) / len(vals)
    rng = random.Random(20261224)
    boots = []
    for _ in range(20000):
        a = [cold[rng.randrange(n)] for _ in range(n)]
        b = [steady[rng.randrange(n)] for _ in range(n)]
        boots.append(sum(b) / n - sum(a) / n)
    boots.sort()
    return {
        "n_cold": len(cold), "n_steady": len(steady),
        "cold_mean_ms": sum(cold) / len(cold),
        "steady_mean_ms": sum(steady) / len(steady),
        "diff_ms": obs,
        "diff_pct": obs / (sum(cold) / len(cold)) * 100,
        "exact_perm_splits": len(vals),
        "exact_perm_two_sided_p": perm,
        "exact_perm_one_sided_steady_gt_cold_p": ge,
        "bootstrap_draws": len(boots),
        "bootstrap_diff_ms_ci95": [boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots))]],
        "bootstrap_diff_pct_ci95": [boots[int(0.025 * len(boots))] / (sum(cold) / len(cold)) * 100, boots[int(0.975 * len(boots))] / (sum(cold) / len(cold)) * 100],
    }


def main():
    out = {}
    for label, fname in CONFIGS:
        j = json.loads((AN / fname).read_text(encoding="utf-8"))
        out[label] = stats(j["cold"]["run_means_ms"], j["steady"]["run_means_ms"])
    # Cross-config contrast: positive = int8 slower than fp32. Both batches
    # were run the same day with the same runner/build/protocol.
    fp = json.loads((AN / "resnet18-vk-thermal-comparison.json").read_text(encoding="utf-8"))
    it = json.loads((AN / "resnet18-int8-vk-thermal-comparison.json").read_text(encoding="utf-8"))
    out["resnet18 int8 - fp32 (steady)"] = stats(fp["steady"]["run_means_ms"], it["steady"]["run_means_ms"])
    out["resnet18 int8 - fp32 (cold)"] = stats(fp["cold"]["run_means_ms"], it["cold"]["run_means_ms"])
    OUT.with_suffix(".json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# 冷/热均值差的run级精确置换与bootstrap（2026-12-24）", "",
             "观测单位=每个run的窗口均值（n=5冷、5热）；双侧精确置换枚举C(10,5)=252种分组；bootstrap在各自组内有放回重采run 20,000次（固定seed=20261224，percentile CI）。小样本pilot辅助统计，不替代更大/多日重复。", "",
             "| 配置 | 冷均值 ms | 热均值 ms | 差ms（%） | 精确置换双侧p | 单侧p（热>冷） | bootstrap差值95%CI ms | bootstrap相对差95%CI |",
             "|---|---:|---:|---:|---:|---:|---|---|"]
    for k, v in out.items():
        if "int8 - fp32" in k:
            lines.append("| %s | %.5f | %.5f | +%.5f（+%.2f%%） | %.4f | — | [%.5f, %.5f] | [%+.2f%%, %+.2f%%] |" % (
                k, v["cold_mean_ms"], v["steady_mean_ms"], v["diff_ms"], v["diff_pct"], v["exact_perm_two_sided_p"], v["bootstrap_diff_ms_ci95"][0], v["bootstrap_diff_ms_ci95"][1], v["bootstrap_diff_pct_ci95"][0], v["bootstrap_diff_pct_ci95"][1]))
        else:
            lines.append("| %s | %.5f | %.5f | +%.5f（+%.2f%%） | %.4f | %.4f | [%.5f, %.5f] | [%+.2f%%, %+.2f%%] |" % (
                k, v["cold_mean_ms"], v["steady_mean_ms"], v["diff_ms"], v["diff_pct"], v["exact_perm_two_sided_p"], v["exact_perm_one_sided_steady_gt_cold_p"], v["bootstrap_diff_ms_ci95"][0], v["bootstrap_diff_ms_ci95"][1], v["bootstrap_diff_pct_ci95"][0], v["bootstrap_diff_pct_ci95"][1]))
    lines += ["", "跨配置行读数：`resnet18 int8 - fp32 (steady/cold)` 的冷/热列分别为fp32与int8的组均值，差值为 **int8 − fp32**（正=int8更慢）。fp32与int8各5条稳态完全分离（fp32 max1.3267 < int8 min1.3930），双侧p=0.00794；冷机也完全分离（fp32 max1.1407 < int8 min1.2637）。",
              "", "解读边界：置换检验把run均值当独立观测，未控制运行顺序/温升历史/跨批漂移；n很小，p值对样本独立性假设敏感。vgg16/int8因冷/热两组完全分离p=2/252≈0.00794；resnet18 fp32冷/热分布有重叠，p值更大、bootstrap CI也提示不确定性。所有结果仅是该机器/pilot的描述性证据，不能当普适热降频概率。"]
    OUT.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
