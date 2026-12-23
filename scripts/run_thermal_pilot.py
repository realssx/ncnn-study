#!/usr/bin/env python3
"""Run repeatable cold/steady thermal trials for one model/backend configuration.

Example:
  python scripts/run_thermal_pilot.py --tag 20261223-vgg16-vk \\
      --model vgg16 --backend vulkan --cold-trials 3 --steady-trials 1

The script waits for GPU idle temperature to fall to --start-temp before every
trial, calls nninsight.collector.run_and_record with the 89C safety guard, and
stores a JSON summary under results/v2/analysis/<tag>-thermal-pilot.json.
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nninsight.collector import run_and_record
from nninsight.telemetry import TelemetryUnavailable, query_gpu


def wait_cool(target_temp, timeout_s, poll_s=5.0, stable_window_s=30.0):
    """Wait for target temperature or for the current idle plateau.

    After repeated sustained runs, the idle floor of this laptop drifted from
    60C to 66C because chassis/ambient warmed up. Waiting for a fixed absolute
    value then fails even though the GPU is already idle-stable. Return
    ``(temp, waited_s, absolute_target_met)`` when temp<=target OR temp is
    within target+1C and the last stable_window_s seconds changed by <=1C
    after at least 60s of cooling. (A 15s window earlier produced false
    plateaus at 72/74C while the chassis was still cooling down.)
    """
    start = time.monotonic()
    samples = []
    while True:
        sample = query_gpu()
        temp = sample.get("gpu_temp_c")
        if temp is None:
            raise TelemetryUnavailable("no GPU temperature reading")
        now = time.monotonic()
        samples.append((now, temp))
        if temp <= target_temp:
            return temp, round(now - start, 1), True
        window = [t for ts, t in samples if now - ts <= stable_window_s]
        elapsed = now - start
        if elapsed >= 60.0 and temp <= target_temp + 1.0 and len(window) >= 3 and (max(window) - min(window)) <= 1.0:
            return temp, round(elapsed, 1), False
        if elapsed >= timeout_s:
            raise TimeoutError("GPU temperature %.1fC did not reach %.1fC or a stable idle plateau within %ss" % (temp, target_temp, timeout_s))
        time.sleep(poll_s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runner", default=str(ROOT / "runner" / "build" / "nninsight_runner.exe"))
    ap.add_argument("--outdir", default=str(ROOT / "results" / "v2"))
    ap.add_argument("--tag", required=True, help="prefix for new run ids")
    ap.add_argument("--model", required=True)
    ap.add_argument("--backend", choices=["cpu", "vulkan"], default="vulkan")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--cold-trials", type=int, default=0)
    ap.add_argument("--steady-trials", type=int, default=0)
    ap.add_argument("--start-temp", type=float, default=65.0, help="idle cooldown target; idle floor drifted 60-63C, so allow <=65C and record actual pre_temp")
    ap.add_argument("--cooldown-timeout", type=float, default=300.0)
    ap.add_argument("--cold-warmup", type=int, default=300)
    ap.add_argument("--cold-loops", type=int, default=500)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--soak-sec", type=float, default=120.0)
    ap.add_argument("--measure-sec", type=float, default=60.0)
    ap.add_argument("--max-temp-c", type=float, default=89.0)
    args = ap.parse_args()

    outdir = Path(args.outdir)
    runner = str(Path(args.runner))
    if not Path(runner).exists():
        raise SystemExit("runner not found: " + runner)
    plan = [("cold", i) for i in range(1, args.cold_trials + 1)] + [("steady", i) for i in range(1, args.steady_trials + 1)]
    if not plan:
        raise SystemExit("nothing to do: specify --cold-trials or --steady-trials")

    summaries = []
    for phase, idx in plan:
        pre_temp, waited, target_met = wait_cool(args.start_temp, args.cooldown_timeout)
        run_id = "%s-%s-r%d" % (args.tag, phase, idx)
        cmd = [runner, "--model", args.model, "--backend", args.backend, "--threads", str(args.threads)]
        if phase == "cold":
            cmd += ["--warmup", str(args.cold_warmup), "--loops", str(args.cold_loops)]
        else:
            cmd += ["--warmup", str(args.warmup), "--warmup-sec", str(args.soak_sec), "--measure-sec", str(args.measure_sec)]
        notes = {
            "phase": "cold_clock_settled" if phase == "cold" else "steady",
            "pre_temp_c": str(pre_temp),
            "start_target_met": str(target_met),
            "cool_wait_s": str(waited),
            "model": args.model,
            "backend": args.backend,
            "timer_protocol": "warmup300_loops500" if phase == "cold" else "warmup10_soak120_measure60",
        }
        print("starting %s (pre_temp=%sC waited=%ss target_met=%s)" % (run_id, pre_temp, waited, target_met), flush=True)
        manifest = run_and_record(cmd, outdir, run_id=run_id, interval_s=1.0, max_temp_c=args.max_temp_c, notes=notes)
        summary = manifest.get("parsed", {}).get("runner_summary", {})
        rec = {
            "run_id": run_id,
            "phase": phase,
            "exit_code": manifest["exit_code"],
            "duration_s": manifest["duration_s"],
            "safety": manifest.get("safety"),
            "pre_temp_c": pre_temp,
            "start_target_met": target_met,
            "cool_wait_s": waited,
            "telemetry": {k: manifest["telemetry"].get(k) for k in ("samples", "temp_c_min", "temp_c_max", "errors")},
            "runner_summary": summary,
        }
        summaries.append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)
        if manifest.get("safety", {}).get("aborted") or manifest["exit_code"] != 0:
            print("trial failed/aborted; stopping sequence", file=sys.stderr, flush=True)
            break

    analysis_dir = outdir / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    out_file = analysis_dir / (args.tag + "-thermal-pilot.json")
    out_file.write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote " + str(out_file), flush=True)


if __name__ == "__main__":
    main()
