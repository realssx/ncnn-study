"""Command line entry point for nninsight."""

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .collector import run_and_record
from .parse import parse_run_dir
from .analyze import summarize_run_dirs, write_summary
from .profile import summarize_profile
from .advisor import advise
from .report import generate_report
from .telemetry import TelemetryUnavailable, query_gpu


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="nninsight", description="Reproducible ncnn inference measurement with GPU telemetry.")
    parser.add_argument("--version", action="version", version="nninsight " + __version__)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("doctor", help="print one nvidia-smi telemetry sample")
    collect = sub.add_parser("collect", help="run a benchmark command and record stdout/stderr/telemetry")
    collect.add_argument("--outdir", default="results/v2", help="directory that receives one subfolder per run")
    collect.add_argument("--run-id", default=None)
    collect.add_argument("--interval", type=float, default=1.0, help="telemetry sampling interval in seconds")
    collect.add_argument("--timeout-s", type=float, default=None)
    collect.add_argument("--max-temp-c", type=float, default=89.0, help="hard safety limit: kill the run when GPU reaches this temperature; <=0 disables")
    collect.add_argument("--note", action="append", default=[], help="extra manifest metadata key=value; repeatable")
    collect.add_argument("bench_cmd", nargs=argparse.REMAINDER, help="command after '--'")
    parse = sub.add_parser("parse", help="parse stdout/stderr of an existing run into parsed.csv")
    parse.add_argument("run_dir")
    analyze = sub.add_parser("analyze", help="summarize repeatability across parsed runs")
    analyze.add_argument("--run-dir", action="append", required=True)
    analyze.add_argument("--out-prefix", required=True, help="path without suffix for CSV/MD outputs")
    prof = sub.add_parser("profile-report", help="parse a NCNN_BENCHMARK run into per-layer CSV/summary JSON")
    prof.add_argument("--run-dir", required=True)
    prof.add_argument("--out-dir", required=True)
    adv = sub.add_parser("advise", help="thermal-aware configuration advice from an evidence pack")
    adv.add_argument("--evidence", required=True)
    adv.add_argument("--model", default=None)
    adv.add_argument("--latency-max-ms", type=float, default=None)
    adv.add_argument("--ppl-max-pct", type=float, default=None)
    adv.add_argument("--temp-max-c", type=float, default=None)
    adv.add_argument("--min-runs", type=int, default=5)
    adv.add_argument("--preference", choices=["latency", "balanced", "accurate", "cool"], default="balanced")
    adv.add_argument("--latency-metric", choices=["p50", "mean"], default="p50")
    adv.add_argument("--out", default=None)
    rep = sub.add_parser("report", help="generate a self-contained HTML report from actual evidence files")
    rep.add_argument("--root", default=".")
    rep.add_argument("--out", required=True)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "doctor":
        try:
            sample = query_gpu()
        except TelemetryUnavailable as exc:
            print("nvidia-smi unavailable: %s" % exc, file=sys.stderr)
            return 1
        print(json.dumps(sample, ensure_ascii=False, indent=2))
        return 0

    if args.command == "collect":
        command = list(args.bench_cmd)
        if command and command[0] == "--":
            command = command[1:]
        if not command:
            print("collect: missing command after '--'", file=sys.stderr)
            return 2
        notes = {}
        for item in args.note:
            if "=" not in item:
                print("collect: --note must be key=value", file=sys.stderr)
                return 2
            key, value = item.split("=", 1)
            notes[key] = value
        manifest = run_and_record(command, Path(args.outdir), run_id=args.run_id, interval_s=args.interval, timeout_s=args.timeout_s, max_temp_c=args.max_temp_c, notes=notes)
        print(json.dumps({"run_id": manifest["run_id"], "exit_code": manifest["exit_code"], "duration_s": manifest["duration_s"], "safety": manifest["safety"], "telemetry": manifest["telemetry"]}, ensure_ascii=False, indent=2))
        return 0

    if args.command == "parse":
        info = parse_run_dir(Path(args.run_dir))
        print(json.dumps(info, ensure_ascii=False, indent=2))
        return 0 if info["kind"] != "unknown" else 1

    if args.command == "analyze":
        kind, metrics = summarize_run_dirs([Path(p) for p in args.run_dir])
        if kind == "unknown":
            print("analyze: no parsed runs", file=sys.stderr)
            return 1
        written = write_summary(kind, metrics, Path(args.out_prefix))
        print(json.dumps({"kind": kind, "runs": len(args.run_dir), "outputs": [str(p) for p in written]}, ensure_ascii=False, indent=2))
        return 0

    if args.command == "profile-report":
        result = summarize_profile(Path(args.run_dir), Path(args.out_dir))
        print(json.dumps({k: result[k] for k in ("run_id", "model", "backend", "iterations_detected", "layers_per_iteration", "layer_sum_median_ms", "e2e_mean_ms", "layer_sum_over_e2e_mean_pct", "top10")}, ensure_ascii=False, indent=2))
        return 0

    if args.command == "advise":
        evidence = json.loads(Path(args.evidence).read_text(encoding="utf-8"))
        result = advise(evidence, model=args.model, latency_max_ms=args.latency_max_ms, ppl_max_pct=args.ppl_max_pct, temp_max_c=args.temp_max_c, min_runs=args.min_runs, preference=args.preference, latency_metric=args.latency_metric)
        text = json.dumps(result, ensure_ascii=False, indent=2)
        if args.out:
            Path(args.out).write_text(text, encoding="utf-8")
        print(text)
        return 0

    if args.command == "report":
        out = generate_report(args.root, args.out)
        print("wrote", out)
        return 0

    return 2
