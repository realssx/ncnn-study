import csv
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

from nninsight.collector import run_and_record
from nninsight.parse import parse_benchmark_text, parse_runner_summary
from nninsight.analyze import _describe
from nninsight.profile import parse_layer_lines, group_iterations
from nninsight.telemetry import TELEMETRY_COLUMNS, parse_gpu_sample


class TelemetryParseTests(unittest.TestCase):
    def test_sample_line(self):
        line = "0, NVIDIA GeForce RTX 4060 Laptop GPU, 581.80, 58, 12.03, 24, 915, 6001, 1102, 0x0000000000000001"
        sample = parse_gpu_sample(line)
        self.assertEqual(sample["gpu_index"], 0)
        self.assertEqual(sample["gpu_name"], "NVIDIA GeForce RTX 4060 Laptop GPU")
        self.assertEqual(sample["gpu_temp_c"], 58.0)
        self.assertEqual(sample["gpu_power_w"], 12.03)
        self.assertEqual(sample["gpu_clock_graphics_mhz"], 915.0)
        self.assertEqual(sample["clock_event_reasons_hex"], "0x0000000000000001")

    def test_na_values_become_none(self):
        line = "0, NVIDIA GeForce RTX 4060 Laptop GPU, 581.80, 58, [N/A], 24, 915, 6001, 1102, 0x0"
        sample = parse_gpu_sample(line)
        self.assertIsNone(sample["gpu_power_w"])

    def test_wrong_field_count_rejected(self):
        with self.assertRaises(ValueError):
            parse_gpu_sample("0, GPU, 58, 12")


class CollectorTests(unittest.TestCase):
    def test_collect_fake_telemetry(self):
        calls = {"n": 0}

        def fake_query():
            calls["n"] += 1
            return {
                "gpu_index": 0,
                "gpu_name": "Fake GPU",
                "driver_version": "1.0",
                "gpu_temp_c": 50 + calls["n"],
                "gpu_power_w": 10.0,
                "gpu_util_pct": 5.0,
                "gpu_clock_graphics_mhz": 900.0,
                "gpu_clock_memory_mhz": 5000.0,
                "gpu_mem_used_mb": 100.0,
                "clock_event_reasons_hex": "0x0",
            }

        with tempfile.TemporaryDirectory() as tmp:
            manifest = run_and_record(
                [sys.executable, "-c", "import time; print('hello nninsight'); time.sleep(0.25)"],
                Path(tmp),
                run_id="unit-test-run",
                interval_s=0.05,
                query=fake_query,
            )
            run_dir = Path(tmp) / "unit-test-run"
            self.assertEqual(manifest["exit_code"], 0)
            self.assertIn("hello nninsight", (run_dir / "stdout.log").read_text(encoding="utf-8"))
            self.assertEqual((run_dir / "stderr.log").read_text(encoding="utf-8"), "")
            with (run_dir / "telemetry.csv").open(newline="", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(list(rows[0].keys()), TELEMETRY_COLUMNS)
            self.assertGreaterEqual(len(rows), 3)
            self.assertEqual(manifest["telemetry"]["gpu_name"], "Fake GPU")
            saved = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["run_id"], "unit-test-run")

    def test_temperature_guard_aborts(self):
        def hot_query():
            return {
                "gpu_index": 0,
                "gpu_name": "Fake GPU",
                "driver_version": "1.0",
                "gpu_temp_c": 90.0,
                "gpu_power_w": 10.0,
                "gpu_util_pct": 99.0,
                "gpu_clock_graphics_mhz": 900.0,
                "gpu_clock_memory_mhz": 5000.0,
                "gpu_mem_used_mb": 100.0,
                "clock_event_reasons_hex": "0x20",
            }

        with tempfile.TemporaryDirectory() as tmp:
            t0 = time.monotonic()
            manifest = run_and_record(
                [sys.executable, "-c", "import time; time.sleep(10)"],
                Path(tmp),
                run_id="unit-test-hot",
                interval_s=0.05,
                max_temp_c=85.0,
                query=hot_query,
            )
            elapsed = time.monotonic() - t0
            self.assertTrue(manifest["safety"]["aborted"])
            self.assertTrue(manifest["safety"]["temp_exceeded"])
            self.assertLess(elapsed, 5.0)


class ParseTests(unittest.TestCase):
    def test_vision_table(self):
        text = "loop_count = 2\nnum_threads = 8\n          squeezenet  min =    2.52  max =    3.12  avg =    2.82\n     squeezenet_int8  min =    2.55  max =    2.65  avg =    2.60\n"
        kind, rows, params = parse_benchmark_text(text)
        self.assertEqual(kind, "vision")
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[1]["model"], "squeezenet_int8")
        self.assertAlmostEqual(rows[1]["avg_ms"], 2.60)
        self.assertEqual(params["num_threads"], 8)

    def test_llm_table_and_noise(self):
        text = (
            "loop_count = 2\n"
            "                         model   prefill tps    decode tps\n\n"
            "                  hunyuan_0.5b        431.00         15.61\n"
            "+ CategoryInfo : NotSpecified: (loop_count = 2:String) [], RemoteException\n"
            "          qwen3_0.6b_int8g32        681.17         15.77\n"
        )
        kind, rows, _ = parse_benchmark_text(text)
        self.assertEqual(kind, "llm")
        self.assertEqual([r["model"] for r in rows], ["hunyuan_0.5b", "qwen3_0.6b_int8g32"])
        self.assertAlmostEqual(rows[1]["decode_tps"], 15.77)

    def test_runner_summary(self):
        text = "NSUM model=vgg16 backend=vulkan threads=8 warmup=10 warmup_sec=120.0 measure_sec=60.0 count=18440 mean_ms=3.2521 min_ms=2.6020 max_ms=5.2690 sd_ms=0.4448 p50_ms=3.1910\n"
        s = parse_runner_summary(text)
        self.assertEqual(s["model"], "vgg16")
        self.assertEqual(s["count"], 18440)
        self.assertAlmostEqual(s["mean_ms"], 3.2521)
        self.assertAlmostEqual(s["p50_ms"], 3.1910)


class StatsTests(unittest.TestCase):
    def test_describe(self):
        s = _describe([2.0, 4.0])
        self.assertEqual(s["n"], 2)
        self.assertAlmostEqual(s["mean"], 3.0)
        self.assertAlmostEqual(s["sd"], 1.41421356, places=5)
        self.assertAlmostEqual(s["cv_pct"], 47.140452, places=3)
        self.assertEqual(s["min"], 2.0)
        self.assertEqual(s["max"], 4.0)


class ProfileParserTests(unittest.TestCase):
    def test_cpu_and_vulkan_units(self):
        text = "Convolution conv1 4.00ms | shape\nReLU relu 1000.00us | shape\nConvolution conv1 2.00ms | x\nReLU relu 500.00us | x\n"
        recs = parse_layer_lines(text)
        self.assertEqual(len(recs), 4)
        self.assertAlmostEqual(recs[1]["ms"], 1.0)
        blocks = group_iterations(recs)
        self.assertEqual([len(b) for b in blocks], [2, 2])
        self.assertEqual(blocks[1][0]["name"], "conv1")


if __name__ == "__main__":
    unittest.main()
