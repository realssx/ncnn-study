"""Run one benchmark command and persist raw stdout/stderr plus telemetry."""

import os
import platform
import socket
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from .telemetry import TelemetryRecorder, query_gpu, utc_now_iso


def default_run_id(command: Sequence[str]) -> str:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    stem = Path(command[0]).stem if command else "run"
    stem = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in stem)
    return "%s-%s" % (stamp, stem)


def run_and_record(
    command: Sequence[str],
    outdir: Path,
    run_id: Optional[str] = None,
    cwd: Optional[Path] = None,
    interval_s: float = 1.0,
    timeout_s: Optional[float] = None,
    max_temp_c: Optional[float] = None,
    query=query_gpu,
    notes: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    """Execute ``command`` and write manifest.stdout/stderr/telemetry to a run folder."""
    if not command:
        raise ValueError("command must not be empty")
    command = [str(part) for part in command]
    run_id = run_id or default_run_id(command)
    run_dir = Path(outdir) / run_id
    run_dir.mkdir(parents=True, exist_ok=False)

    stdout_path = run_dir / "stdout.log"
    stderr_path = run_dir / "stderr.log"
    telemetry_path = run_dir / "telemetry.csv"
    manifest_path = run_dir / "manifest.json"

    recorder = TelemetryRecorder(run_id, telemetry_path, interval_s=interval_s, query=query)
    started_at = utc_now_iso()
    t0 = time.monotonic()
    exit_code = None
    timed_out = False
    safety_aborted = False
    error = None

    recorder.start()
    try:
        with stdout_path.open("wb") as stdout_fh, stderr_path.open("wb") as stderr_fh:
            try:
                proc = subprocess.Popen(command, cwd=str(cwd) if cwd else None, stdout=stdout_fh, stderr=stderr_fh)
                deadline = (time.monotonic() + timeout_s) if timeout_s is not None else None
                # Poll so a hot GPU can be stopped between telemetry samples. The
                # recorder samples at interval_s; killing the child leaves all
                # evidence in place and is reported in manifest.safety.
                while proc.poll() is None:
                    temp = recorder.last_temp_c
                    if max_temp_c is not None and max_temp_c > 0 and temp is not None and temp >= max_temp_c:
                        safety_aborted = True
                        proc.kill()
                        break
                    if deadline is not None and time.monotonic() >= deadline:
                        timed_out = True
                        proc.kill()
                        break
                    time.sleep(0.2)
                exit_code = proc.wait()
            except OSError as exc:
                error = str(exc)
    finally:
        recorder.stop()

    duration_s = round(time.monotonic() - t0, 3)
    telemetry = recorder.summary()
    temp_exceeded = max_temp_c is not None and max_temp_c > 0 and telemetry["temp_c_max"] is not None and telemetry["temp_c_max"] >= max_temp_c
    safety = {
        "max_temp_c": max_temp_c,
        "aborted": safety_aborted,
        "temp_exceeded": bool(temp_exceeded),
        "peak_temp_c": telemetry.get("temp_c_max"),
    }
    manifest = {
        "schema_version": "0.1",
        "protocol_version": "1.0",
        "run_id": run_id,
        "started_at_utc": started_at,
        "finished_at_utc": utc_now_iso(),
        "duration_s": duration_s,
        "command": command,
        "cwd": str(Path(cwd).resolve()) if cwd else os.getcwd(),
        "exit_code": exit_code,
        "timed_out": timed_out,
        "error": error,
        "safety": safety,
        "host": {
            "hostname": socket.gethostname(),
            "platform": platform.platform(),
            "python": sys.version.split()[0],
        },
        "telemetry": telemetry,
        "files": {
            "stdout": "stdout.log",
            "stderr": "stderr.log",
            "telemetry": "telemetry.csv",
        },
        "notes": dict(notes or {}),
    }
    import json

    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    # Convert benchmark table lines (if any) into a derived CSV. Raw stdout and
    # stderr remain untouched. Generic commands simply produce kind=unknown.
    from .parse import parse_run_dir

    manifest["parsed"] = parse_run_dir(run_dir)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest
