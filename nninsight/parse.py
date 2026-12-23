"""Parsers for benchncnn / benchncnn_llm log output.

Both tools write their result tables to stderr on Windows, so callers pass the
combined text of stdout and stderr.
"""

import csv
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple


VISION_RE = re.compile(
    r"^\s*(\S+)\s+min\s*=\s*([\d.]+)\s+max\s*=\s*([\d.]+)\s+avg\s*=\s*([\d.]+)\s*$"
)
LLM_RE = re.compile(r"^\s*(\S+)\s+([\d.]+)\s+([\d.]+)\s*$")
PARAM_RE = re.compile(r"^\s*(loop_count|num_threads|powersave|gpu_device|cooling_down)\s*=\s*(-?\d+)\s*$")


def parse_runner_summary(text: str) -> Dict[str, object]:
    """Parse the ``NSUM key=value ...`` line emitted by nninsight_runner."""
    for line in text.splitlines():
        if not line.startswith("NSUM "):
            continue
        out: Dict[str, object] = {}
        for token in line.split()[1:]:
            if "=" not in token:
                continue
            key, raw = token.split("=", 1)
            try:
                out[key] = int(raw)
            except ValueError:
                try:
                    out[key] = float(raw)
                except ValueError:
                    out[key] = raw
        return out
    return {}


def parse_benchmark_text(text: str) -> Tuple[str, List[Dict[str, object]], Dict[str, int]]:
    """Detect and parse a benchmark table.

    Returns ``(kind, rows, parameters)`` where kind is ``vision``/``llm``/``unknown``.
    Only lines that look like full result rows are accepted, so PowerShell error
    noise in old logs is ignored.
    """
    vision: List[Dict[str, object]] = []
    llm: List[Dict[str, object]] = []
    params: Dict[str, int] = {}
    for line in text.splitlines():
        m = PARAM_RE.match(line)
        if m:
            params[m.group(1)] = int(m.group(2))
            continue
        m = VISION_RE.match(line)
        if m:
            vision.append(
                {
                    "model": m.group(1),
                    "min_ms": float(m.group(2)),
                    "max_ms": float(m.group(3)),
                    "avg_ms": float(m.group(4)),
                }
            )
            continue
        # LLM rows are accepted only after the table header was seen, so other
        # three-column progress lines cannot be mistaken for results.
        if "model" in line and "prefill tps" in line and "decode tps" in line:
            continue
    in_llm_table = False
    for line in text.splitlines():
        if "prefill tps" in line and "decode tps" in line:
            in_llm_table = True
            continue
        if not in_llm_table:
            continue
        m = LLM_RE.match(line)
        if m:
            llm.append({"model": m.group(1), "prefill_tps": float(m.group(2)), "decode_tps": float(m.group(3))})

    if vision:
        return "vision", vision, params
    if llm:
        return "llm", llm, params
    return "unknown", [], params


def parse_run_dir(run_dir: Path) -> Dict[str, object]:
    """Create ``parsed.csv`` in a run folder and attach a summary to manifest."""
    run_dir = Path(run_dir)
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    text = ""
    for name in ("stdout.log", "stderr.log"):
        path = run_dir / name
        if path.exists():
            text += path.read_text(encoding="utf-8", errors="replace") + "\n"
    kind, rows, params = parse_benchmark_text(text)
    parsed_info: Dict[str, object] = {"kind": kind, "rows": len(rows), "params": params}
    runner_summary = parse_runner_summary(text)
    if runner_summary:
        parsed_info["runner_summary"] = runner_summary
    if rows:
        out_csv = run_dir / "parsed.csv"
        columns = list(rows[0].keys())
        with out_csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=["run_id"] + columns)
            writer.writeheader()
            for row in rows:
                writer.writerow({"run_id": manifest.get("run_id", run_dir.name), **row})
        parsed_info["file"] = "parsed.csv"
        parsed_info["columns"] = columns
    manifest["parsed"] = parsed_info
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return parsed_info
