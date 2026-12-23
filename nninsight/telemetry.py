"""GPU telemetry capture through nvidia-smi.

Only the Python standard library is used so the collector can run on a clean
Windows/Linux laptop without installing packages.
"""

import csv
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from threading import Event, Lock, Thread
from typing import Callable, Dict, List, Optional


class TelemetryUnavailable(RuntimeError):
    """Raised when nvidia-smi cannot provide a telemetry sample."""


RAW_FIELDS = [
    ("index", "gpu_index", int),
    ("name", "gpu_name", str),
    ("driver_version", "driver_version", str),
    ("temperature.gpu", "gpu_temp_c", float),
    ("power.draw", "gpu_power_w", float),
    ("utilization.gpu", "gpu_util_pct", float),
    ("clocks.current.graphics", "gpu_clock_graphics_mhz", float),
    ("clocks.current.memory", "gpu_clock_memory_mhz", float),
    ("memory.used", "gpu_mem_used_mb", float),
    ("clocks_event_reasons.active", "clock_event_reasons_hex", str),
]

TELEMETRY_COLUMNS = [
    "run_id",
    "t_s",
    "wall_time_utc",
    "gpu_index",
    "gpu_name",
    "gpu_temp_c",
    "gpu_power_w",
    "gpu_util_pct",
    "gpu_clock_graphics_mhz",
    "gpu_clock_memory_mhz",
    "gpu_mem_used_mb",
    "clock_event_reasons_hex",
]


def _optional_number(value: str, cast: Callable):
    value = value.strip()
    if not value or value.startswith("[") or value in {"N/A", "--"}:
        return None
    try:
        return cast(value)
    except ValueError:
        return None


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def parse_gpu_sample(line: str) -> Dict[str, object]:
    """Parse one ``nvidia-smi --format=csv,noheader,nounits`` line."""
    values = next(csv.reader([line], skipinitialspace=True), [])
    if len(values) != len(RAW_FIELDS):
        raise ValueError("expected %d nvidia-smi fields, got %d: %r" % (len(RAW_FIELDS), len(values), line))

    sample: Dict[str, object] = {}
    for value, (_, column, cast) in zip(values, RAW_FIELDS):
        value = value.strip()
        if cast is str:
            sample[column] = value
        elif cast is int:
            sample[column] = _optional_number(value, int)
        else:
            sample[column] = _optional_number(value, float)
    return sample


def query_gpu(timeout_s: float = 3.0) -> Dict[str, object]:
    """Return one telemetry sample for the first NVIDIA GPU.

    The collector is intentionally NVIDIA-only for now. A CPU-only machine or
    missing driver results in TelemetryUnavailable and the benchmark can still
    record its stdout/stderr; absence of GPU samples is never fabricated.
    """
    command = [
        "nvidia-smi",
        "--query-gpu=" + ",".join(field for field, _, _ in RAW_FIELDS),
        "--format=csv,noheader,nounits",
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=timeout_s, encoding="utf-8", errors="replace")
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise TelemetryUnavailable(str(exc)) from exc
    if result.returncode != 0:
        raise TelemetryUnavailable((result.stderr or result.stdout or "nvidia-smi failed").strip())
    lines = [line for line in result.stdout.splitlines() if line.strip()]
    if not lines:
        raise TelemetryUnavailable("nvidia-smi returned no rows")
    return parse_gpu_sample(lines[0])


class TelemetryRecorder:
    """Sample GPU telemetry periodically into a CSV file while a run is active."""

    def __init__(
        self,
        run_id: str,
        output_path: Path,
        interval_s: float = 1.0,
        query: Callable[[], Dict[str, object]] = query_gpu,
    ):
        if interval_s <= 0:
            raise ValueError("interval_s must be positive")
        self.run_id = run_id
        self.output_path = Path(output_path)
        self.interval_s = float(interval_s)
        self.query = query
        self.rows: List[Dict[str, object]] = []
        self.errors = 0
        self.last_error: Optional[str] = None
        self._lock = Lock()
        self._stop = Event()
        self._thread: Optional[Thread] = None
        self._t0: Optional[float] = None

    def _record(self) -> None:
        try:
            sample = self.query()
        except Exception as exc:  # telemetry must never kill the measured workload
            with self._lock:
                self.errors += 1
                self.last_error = str(exc)
            return

        row: Dict[str, object] = {
            "run_id": self.run_id,
            "t_s": round(time.monotonic() - self._t0, 3),
            "wall_time_utc": utc_now_iso(),
        }
        for key in TELEMETRY_COLUMNS[3:]:
            row[key] = sample.get(key)
        with self._lock:
            self.rows.append(row)

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            self._record()

    def _write_all(self) -> None:
        with self._lock:
            rows = list(self.rows)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        with self.output_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=TELEMETRY_COLUMNS)
            writer.writeheader()
            for row in rows:
                writer.writerow({key: ("" if row.get(key) is None else row.get(key)) for key in TELEMETRY_COLUMNS})

    @property
    def last_temp_c(self):
        with self._lock:
            for row in reversed(self.rows):
                value = row.get("gpu_temp_c")
                if isinstance(value, (int, float)):
                    return float(value)
        return None

    def start(self) -> None:
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self._t0 = time.monotonic()
        self._record()
        self._thread = Thread(target=self._loop, name="nninsight-telemetry", daemon=True)
        self._thread.start()
        self._write_all()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self.interval_s + 5.0)
        self._record()
        self._write_all()

    def summary(self) -> Dict[str, object]:
        with self._lock:
            rows = list(self.rows)
        temps = [row["gpu_temp_c"] for row in rows if isinstance(row.get("gpu_temp_c"), (int, float))]
        powers = [row["gpu_power_w"] for row in rows if isinstance(row.get("gpu_power_w"), (int, float))]
        gpu = next((row for row in rows if row.get("gpu_name")), None)
        return {
            "method": "nvidia-smi",
            "interval_s": self.interval_s,
            "samples": len(rows),
            "errors": self.errors,
            "last_error": self.last_error,
            "gpu_index": gpu.get("gpu_index") if gpu else None,
            "gpu_name": gpu.get("gpu_name") if gpu else None,
            "gpu_driver": gpu.get("driver_version") if gpu else None,
            "temp_c_min": min(temps) if temps else None,
            "temp_c_max": max(temps) if temps else None,
            "power_w_min": min(powers) if powers else None,
            "power_w_max": max(powers) if powers else None,
            "first_sample": rows[0] if rows else None,
            "last_sample": rows[-1] if rows else None,
        }
