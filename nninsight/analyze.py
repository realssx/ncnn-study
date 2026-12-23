"""Repeatability statistics for nninsight runs."""

import csv
from pathlib import Path
from statistics import mean, stdev
from typing import Dict, Iterable, List


def _read_rows(run_dir: Path) -> List[Dict[str, str]]:
    path = Path(run_dir) / "parsed.csv"
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _describe(values: List[float]) -> Dict[str, object]:
    n = len(values)
    avg = mean(values)
    sd = stdev(values) if n > 1 else 0.0
    lo = min(values)
    hi = max(values)
    return {
        "n": n,
        "mean": avg,
        "sd": sd,
        "cv_pct": (sd / avg * 100.0) if avg else None,
        "min": lo,
        "max": hi,
        "range_pct": ((hi - lo) / avg * 100.0) if avg else None,
    }


def summarize_run_dirs(run_dirs: Iterable[Path]):
    """Return ``kind -> metric -> list of per-model stats``.

    Vision rows expose ``avg_ms``; LLM rows expose ``prefill_tps`` and
    ``decode_tps``.
    """
    run_dirs = [Path(d) for d in run_dirs]
    per_run = []
    kind = None
    metrics = []
    for run_dir in run_dirs:
        rows = _read_rows(run_dir)
        if not rows:
            continue
        if "avg_ms" in rows[0]:
            run_kind = "vision"
            metrics = ["avg_ms"]
        elif "decode_tps" in rows[0]:
            run_kind = "llm"
            metrics = ["prefill_tps", "decode_tps"]
        else:
            continue
        if kind is None:
            kind = run_kind
        if run_kind != kind:
            raise ValueError("mixed run kinds are not supported: %s vs %s" % (kind, run_kind))
        per_run.append((run_dir.name, {row["model"]: row for row in rows}))
    if kind is None:
        return "unknown", {}

    metrics_out = {}
    for metric in metrics:
        models = sorted({m for _, table in per_run for m in table})
        records = []
        for model in models:
            values = []
            for _, table in per_run:
                if model in table and table[model].get(metric) not in (None, ""):
                    values.append(float(table[model][metric]))
            if not values:
                continue
            rec = {"model": model}
            rec.update(_describe(values))
            rec["values"] = ";".join("%.4f" % v for v in values)
            records.append(rec)
        records.sort(key=lambda r: r["cv_pct"] if r["cv_pct"] is not None else -1, reverse=True)
        metrics_out[metric] = records
    return kind, metrics_out


def write_summary(kind: str, metrics_out: Dict[str, List[Dict[str, object]]], out_prefix: Path) -> List[Path]:
    out_prefix = Path(out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    written = []
    for metric, records in metrics_out.items():
        csv_path = out_prefix.with_name(out_prefix.name + "-" + metric + ".csv") if len(metrics_out) > 1 else out_prefix.with_suffix(".csv")
        columns = ["model", "n", "mean", "sd", "cv_pct", "min", "max", "range_pct", "values"]
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=columns)
            writer.writeheader()
            for rec in records:
                writer.writerow({k: (("%.6f" % rec[k]) if isinstance(rec.get(k), float) else rec.get(k)) for k in columns})
        written.append(csv_path)

    md_path = out_prefix.with_suffix(".md")
    lines = ["# Repeatability summary (%s)" % kind, ""]
    for metric, records in metrics_out.items():
        cvs = [r["cv_pct"] for r in records if r["cv_pct"] is not None]
        lines += ["## %s" % metric, "", "models: %d; CV%% min %.2f / median %.2f / max %.2f" % (len(records), min(cvs), sorted(cvs)[len(cvs) // 2], max(cvs)), "", "| model | n | mean | sd | CV% | min | max |", "|---|---:|---:|---:|---:|---:|---:|"]
        for r in records:
            lines.append("| %s | %d | %.4f | %.4f | %.2f | %.4f | %.4f |" % (r["model"], r["n"], r["mean"], r["sd"], r["cv_pct"], r["min"], r["max"]))
        lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    written.append(md_path)
    return written
