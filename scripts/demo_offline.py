#!/usr/bin/env python3
"""Offline demo: rebuild evidence pack, run two real advisor scenarios, regenerate HTML report.

No GPU / no model re-run needed; uses committed results/v2 artifacts only.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nninsight.evidence import build_evidence_pack
from nninsight.advisor import advise
from nninsight.report import generate_report


def main():
    print("== nninsight offline demo (no GPU, no re-measure) ==")
    pack = build_evidence_pack(ROOT / "results" / "v2", ROOT / "evidence" / "wishlist_v1.json", max_start_temp_c=66.0, min_valid_n=5)
    out_pack = ROOT / "evidence" / "evidence_pack_v1.json"
    out_pack.write_text(json.dumps(pack, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[1/4] rebuilt evidence pack:", len(pack["candidates"]), "candidates ->", out_pack.relative_to(ROOT))
    for c in pack["candidates"]:
        st = c.get("steady") or {}
        acc = c.get("accuracy") or {}
        print("      %-40s %-11s n=%-3s ppL_delta=%s" % (c["id"], c["status"], st.get("n_runs", "-"), ("%.4f%%" % acc["delta_pct"]) if acc.get("delta_pct") is not None else "-"))

    an = ROOT / "results" / "v2" / "analysis"
    scenarios = [
        ("advisor_demo_vgg16_real.json", dict(model="vgg16", latency_max_ms=3.5, temp_max_c=88.0, min_runs=5, preference="balanced")),
        ("advisor_demo_resnet18_fp32_vs_int8_real.json", dict(model="resnet18", latency_max_ms=2.0, temp_max_c=86.0, min_runs=5, preference="balanced")),
        ("advisor_demo_qwen3_real.json", dict(model="qwen3_0.6b", ppl_max_pct=1.0, min_runs=5, preference="accurate")),
    ]
    print("[2/4] real advisor runs")
    for fname, kwargs in scenarios:
        r = advise(pack, **kwargs)
        (an / fname).write_text(json.dumps(r, ensure_ascii=False, indent=2), encoding="utf-8")
        print("      %-26s status=%-26s recommended=%s pending=%s" % (kwargs["model"], r["status"], r["recommended"], [x["id"] for x in r["pending_or_insufficient"]]))
    print("[3/4] rendered self-contained HTML report")
    out_html = an / "nninsight_report.html"
    generate_report(ROOT, out_html)
    print("      ->", out_html.relative_to(ROOT))
    print("[4/4] done. Suggested demo next: open the HTML report / run docs/09 script; run tests with: python -m unittest discover -s tests -p \"test_nninsight.py\"")


if __name__ == "__main__":
    main()
