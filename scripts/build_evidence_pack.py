#!/usr/bin/env python3
"""Build evidence/evidence_pack_v1.json by generic ingestion of actual run artifacts."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nninsight.evidence import build_evidence_pack

pack = build_evidence_pack(ROOT / "results" / "v2", ROOT / "evidence" / "wishlist_v1.json", max_start_temp_c=66.0, min_valid_n=5)
out = ROOT / "evidence" / "evidence_pack_v1.json"
out.write_text(json.dumps(pack, ensure_ascii=False, indent=2), encoding="utf-8")
print("wrote", out)
for c in pack["candidates"]:
    st = c.get("steady") or {}
    print(" %-42s status=%-11s n=%s mean=%s p50=%s temp=%s acc_delta=%s" % (
        c["id"], c["status"], st.get("n_runs"), st.get("mean_ms"), st.get("p50_ms"), st.get("peak_temp_c"),
        (c.get("accuracy") or {}).get("delta_pct")))
print("audit: steady", len(pack["ingest_audit"]["steady"]), "accuracy", len(pack["ingest_audit"]["accuracy"]))
