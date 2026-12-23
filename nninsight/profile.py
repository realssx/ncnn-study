"""Parse ncnn NCNN_BENCHMARK per-layer timing lines and summarize a profile run."""

import csv
import json
import re
import statistics
from pathlib import Path
from typing import Dict, List, Tuple


LINE_RE = re.compile(r"^\s*([A-Za-z][A-Za-z0-9_]*)\s+(\S+)\s+([\d.]+)(ms|us)\s*\|")


def parse_layer_lines(text: str) -> List[Dict[str, object]]:
    records = []
    for line in text.splitlines():
        m = LINE_RE.match(line)
        if not m:
            continue
        value = float(m.group(3))
        if m.group(4) == "us":
            value /= 1000.0
        records.append({"type": m.group(1), "name": m.group(2), "ms": value})
    return records


def group_iterations(records: List[Dict[str, object]]) -> List[List[Dict[str, object]]]:
    blocks = []
    first_key = None
    for rec in records:
        key = (rec["type"], rec["name"])
        if first_key is None:
            first_key = key
        if blocks and key == first_key:
            blocks.append([])
        if not blocks:
            blocks.append([])
        blocks[-1].append(rec)
    return blocks


def summarize_profile(run_dir: Path, out_dir: Path) -> Dict[str, object]:
    run_dir = Path(run_dir)
    out_dir = Path(out_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    text = "\n".join((run_dir / name).read_text(encoding="utf-8", errors="replace") for name in ("stdout.log", "stderr.log"))
    records = parse_layer_lines(text)
    blocks = group_iterations(records)
    if not blocks or not records:
        raise ValueError("no NCNN_BENCHMARK layer lines found in " + str(run_dir))

    summary = manifest.get("parsed", {}).get("runner_summary", {})
    warmup_iters = int(summary.get("warmup", 0) or 0)
    measured_blocks = blocks[warmup_iters:] if warmup_iters > 0 and len(blocks) > warmup_iters else blocks
    grouped = {}
    for block in measured_blocks:
        for rec in block:
            grouped.setdefault((str(rec["type"]), str(rec["name"])), []).append(float(rec["ms"]))
    rows = []
    for (typ, name), values in grouped.items():
        rows.append(
            {
                "type": typ,
                "name": name,
                "count": len(values),
                "median_ms": statistics.median(values),
                "mean_ms": statistics.mean(values),
                "min_ms": min(values),
                "max_ms": max(values),
            }
        )
    total_median = sum(r["median_ms"] for r in rows)
    for r in rows:
        r["share_pct"] = r["median_ms"] / total_median * 100.0 if total_median else 0.0
    rows.sort(key=lambda r: r["median_ms"], reverse=True)

    e2e_mean = summary.get("mean_ms")
    e2e_p50 = summary.get("p50_ms")
    result = {
        "run_id": manifest.get("run_id", run_dir.name),
        "model": summary.get("model"),
        "backend": summary.get("backend"),
        "threads": summary.get("threads"),
        "layer_records": len(records),
        "iterations_detected": len(blocks),
        "warmup_iterations_skipped": warmup_iters if len(blocks) > warmup_iters else 0,
        "measured_iterations": len(measured_blocks),
        "layers_per_iteration": sorted(set(len(b) for b in measured_blocks)),
        "distinct_layers": len(rows),
        "layer_sum_median_ms": total_median,
        "e2e_mean_ms": e2e_mean,
        "e2e_p50_ms": e2e_p50,
        "layer_sum_over_e2e_mean_pct": (total_median / e2e_mean * 100.0) if e2e_mean else None,
        "overhead_proxy_ms": (e2e_mean - total_median) if e2e_mean is not None else None,
        "note": "Profile attribution only. NCNN_BENCHMARK builds add per-layer instrumentation; absolute timings are not the official performance numbers. The remainder (e2e - layer sum) includes framework/extractor/allocation overhead and measurement noise.",
        "top10": rows[:10],
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "profile_layers.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["type", "name", "count", "median_ms", "mean_ms", "min_ms", "max_ms", "share_pct"])
        writer.writeheader()
        for r in rows:
            writer.writerow({k: ("%.5f" % r[k]) if isinstance(r[k], float) else r[k] for k in writer.fieldnames})
    (out_dir / "profile_summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result
