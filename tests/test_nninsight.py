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
from nninsight.advisor import advise
from nninsight.evidence import build_evidence_pack
from nninsight.report import generate_report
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


class AdvisorTests(unittest.TestCase):
    def _cand(self, cid, lat, temp, acc, n=5, status="valid"):
        c = {
            "id": cid, "model": "m", "backend": "cpu", "precision": "fp32", "threads": 8,
            "status": status,
            "steady": {"n_runs": n, "mean_ms": lat + 0.1, "p50_ms": lat, "peak_temp_c": temp, "cv_pct": 3.0},
            "accuracy": ({"delta_pct": acc, "ppl": 1.0 + acc / 100.0} if acc is not None else None),
        }
        return c

    def test_constraints_pareto_and_preference(self):
        ev = {"candidates": [
            self._cand("fast_hot", 3.0, 86.0, 0.0),
            self._cand("slow_cool", 5.0, 70.0, 0.0),
            self._cand("lossy", 2.0, 75.0, 8.0),
            self._cand("too_hot", 2.5, 90.0, 0.0),
            self._cand("under", 2.0, 70.0, 0.0, n=2),
        ]}
        r = advise(ev, model="m", latency_max_ms=6.0, ppl_max_pct=5.0, temp_max_c=86.5, min_runs=5, preference="latency")
        self.assertEqual({x["id"] for x in r["feasible"]}, {"fast_hot", "slow_cool"})
        self.assertEqual({x["id"] for x in r["frontier"]}, {"fast_hot", "slow_cool"})
        self.assertEqual(r["recommended"], "fast_hot")
        self.assertEqual(r["status"], "recommendation_available")
        self.assertEqual({x["id"] for x in r["excluded"]}, {"lossy", "too_hot"})
        self.assertEqual({x["id"] for x in r["pending_or_insufficient"]}, {"under"})

    def test_single_valid_option_is_not_forced_recommendation(self):
        ev = {"candidates": [self._cand("only", 3.0, 80.0, 0.0), self._cand("missing", 2.0, 70.0, None, status="pending")]}
        r = advise(ev, model="m", min_runs=5)
        self.assertIsNone(r["recommended"])
        self.assertEqual(r["status"], "single_valid_option_only")
        self.assertEqual(len(r["frontier"]), 1)

    def test_missing_accuracy_blocks_accuracy_budget(self):
        ev = {"candidates": [self._cand("no_acc", 3.0, 80.0, None)]}
        r = advise(ev, model="m", ppl_max_pct=5.0, min_runs=5)
        self.assertEqual(len(r["feasible"]), 0)
        self.assertIn("missing_accuracy_evidence", r["all_considered"][0]["reasons"])

    def test_real_evidence_pack_is_evidence_gated(self):
        root = Path(__file__).resolve().parents[1]
        ev = json.loads((root / "evidence" / "evidence_pack_v1.json").read_text(encoding="utf-8"))
        r = advise(ev, model="vgg16", latency_max_ms=3.5, temp_max_c=88.0, min_runs=5)
        self.assertEqual(r["status"], "single_valid_option_only")
        self.assertIsNone(r["recommended"])
        self.assertEqual([x["id"] for x in r["frontier"]], ["vgg16/vulkan/fp32/t8"])
        self.assertIn("vgg16/cpu/fp32/t8", {x["id"] for x in r["pending_or_insufficient"]})

    def test_missing_accuracy_warns_performance_only(self):
        a = self._cand("fp32fast", 3.0, 84.0, None)
        b = self._cand("int8cool", 4.0, 80.0, None)
        b["precision"] = "int8"
        r = advise({"candidates": [a, b]}, model="m", min_runs=5, preference="latency")
        self.assertEqual(r["status"], "recommendation_available")
        self.assertEqual(r["recommended"], "fp32fast")
        self.assertTrue(any("accuracy_not_measured" in w for w in r["evidence_warnings"]))


class EvidenceIngestTests(unittest.TestCase):
    def test_generic_ingest_from_real_runs(self):
        root = Path(__file__).resolve().parents[1]
        pack = build_evidence_pack(root / "results" / "v2", root / "evidence" / "wishlist_v1.json", max_start_temp_c=66.0, min_valid_n=5)
        by_id = {c["id"]: c for c in pack["candidates"]}
        v = by_id["vgg16/vulkan/fp32/t8"]
        self.assertEqual(v["status"], "valid")
        self.assertEqual(v["steady"]["n_runs"], 5)
        self.assertAlmostEqual(v["steady"]["mean_ms"], 3.17942, places=5)
        self.assertAlmostEqual(v["steady"]["p50_ms"], 3.128, places=5)
        self.assertEqual(v["steady"]["throttled_runs"], 5)
        r = by_id["resnet18/vulkan/fp32/t8"]
        self.assertEqual(r["status"], "valid")
        self.assertEqual(r["steady"]["n_runs"], 5)
        self.assertAlmostEqual(r["steady"]["mean_ms"], 1.21542, places=5)
        i = by_id["resnet18/vulkan/int8/t8"]
        self.assertEqual(i["status"], "valid")
        self.assertEqual(i["steady"]["n_runs"], 5)
        self.assertAlmostEqual(i["steady"]["mean_ms"], 1.40442, places=5)
        excluded = {a["run_id"]: a for a in pack["ingest_audit"]["steady"] if not a.get("included")}
        self.assertIn("20261223-resnet18-vk-steady-r2", excluded)
        self.assertIn("20261223-resnet18-vk-steady-r3", excluded)
        self.assertNotIn("20261223-prof2-vgg16-cpu", [a.get("run_id") for a in pack["ingest_audit"]["steady"]])
        q = by_id["qwen3_0.6b/cpu/int8_block64/t8"]
        self.assertEqual(q["status"], "pending")
        self.assertAlmostEqual(q["accuracy"]["delta_pct"], 0.9448180592366517, places=6)
        self.assertEqual(q["accuracy"]["primary_corpus"], "corpus_v2")
        self.assertEqual(q["accuracy"]["corpus_tokens"], 738)
        self.assertEqual(len(q["accuracy"]["all_corpus_probes"]), 4)
        self.assertEqual(len(q["accuracy"]["context_probes"]), 2)
        self.assertEqual(q["accuracy"]["task_accuracy"]["correct"], 27)
        self.assertEqual(q["accuracy"]["task_accuracy"]["total"], 40)
        self.assertEqual(len(q["accuracy"]["task_accuracy"]["sets"]), 2)
        f = by_id["qwen3_0.6b/cpu/fp32/t8"]
        self.assertEqual(f["accuracy"]["task_accuracy"]["correct"], 26)
        self.assertEqual(f["accuracy"]["task_accuracy"]["total"], 40)


class ReportTests(unittest.TestCase):
    def test_report_generation_from_real_evidence(self):
        import tempfile
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as td:
            out = generate_report(root, Path(td) / "report.html")
            text = out.read_text(encoding="utf-8")
        self.assertTrue(text.startswith("<!DOCTYPE html>"))
        self.assertTrue(text.rstrip().endswith("</html>"))
        self.assertIn("<svg", text)
        for needle in ("+14.62%", "3.17942", "2.77392", "68.833029", "69.207260", "48.706732", "49.166922", "52.255171", "13/20", "15/20", "single_valid_option_only", "insufficient_evidence", "REJECTED.md"):
            self.assertIn(needle, text)
        self.assertIn("The capital of France is Paris.", text)
        self.assertIn("26/40", text)
        self.assertIn("27/40", text)
        self.assertNotIn("100%%", text)


if __name__ == "__main__":
    unittest.main()
