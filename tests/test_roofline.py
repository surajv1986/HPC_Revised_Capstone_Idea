"""Tests for the analytic arithmetic-intensity models and Nsight Compute traffic parsing."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from roofline import analyse, load_measured, model_for, parse_ncu_details, roof, tiled_bytes, no_reuse_bytes

NCU_DETAILS = (
    '"ID","Kernel Name","Section Name","Metric Name","Metric Unit","Metric Value"\n'
    '"0","tiled_matmul(const float*, const float*, float*, unsigned long)","Command line profiler metrics",'
    '"dram__bytes_read.sum","byte","1,048,576"\n'
    '"0","tiled_matmul(const float*, const float*, float*, unsigned long)","Command line profiler metrics",'
    '"dram__bytes_write.sum","Mbyte","1"\n'
    '"0","tiled_matmul(const float*, const float*, float*, unsigned long)","Command line profiler metrics",'
    '"lts__t_bytes.sum","byte","536870912"\n'
)


def summary_row(variant, n, median, scope, tile="", threads=""):
    return {"variant": variant, "n": str(n), "threads_actual": threads, "tile": tile,
            "timing_scope": scope, "median_ms": str(median)}


class RooflineTests(unittest.TestCase):
    def test_analytic_models(self):
        n = 1024
        self.assertAlmostEqual(model_for("cuda-tiled", n, 16)[1], 2 * n ** 3 / (8 * n ** 3 / 16 + 4 * n * n))
        self.assertAlmostEqual(model_for("cuda-tiled", 4096, 16)[1], 4.0, delta=0.01)
        self.assertAlmostEqual(model_for("cuda-basic", 4096, 16)[1], 0.25, places=3)
        self.assertEqual(model_for("serial", n, None)[0], "no_reuse")
        # Partial tiles are rounded up to whole tile loads.
        self.assertEqual(tiled_bytes(17, 16), 8 * 16 * 16 * 8 + 4 * 17 * 17)
        self.assertGreater(no_reuse_bytes(n), tiled_bytes(n, 16))

    def test_roof_requires_both_peaks(self):
        self.assertEqual(roof(4.0, 5000.0, None), "")
        self.assertEqual(roof(4.0, 5000.0, 200.0), 800.0)
        self.assertEqual(roof(100.0, 5000.0, 200.0), 5000.0)

    def test_parse_ncu_details_with_units(self):
        parsed = parse_ncu_details(NCU_DETAILS)["tiled_matmul"]
        self.assertEqual(parsed["dram__bytes_read.sum"], 1048576.0)
        self.assertEqual(parsed["dram__bytes_write.sum"], 1e6)
        self.assertEqual(parsed["lts__t_bytes.sum"], 536870912.0)

    def test_analyse_skips_transfer_scope_and_attaches_measurements(self):
        rows = [summary_row("serial", 1024, 1000.0, "cpu_compute"),
                summary_row("cuda-tiled", 1024, 2.0, "gpu_kernel", tile="16"),
                summary_row("cuda-tiled", 1024, 9.0, "gpu_transfer_inclusive", tile="16")]
        measured = {"cuda-tiled": parse_ncu_details(NCU_DETAILS)["tiled_matmul"]}
        records = analyse(rows, 1024, measured, None, None)
        self.assertEqual([r["timing_scope"] for r in records], ["cpu_compute", "gpu_kernel"])
        tiled = records[1]
        self.assertAlmostEqual(tiled["achieved_gflops"], 2 * 1024 ** 3 / 2e6)
        self.assertAlmostEqual(tiled["ai_measured_dram"], 2 * 1024 ** 3 / (1048576.0 + 1e6))
        self.assertEqual(records[0]["ai_measured_dram"], "")

    def test_load_measured_reads_profile_summary(self):
        root = Path(__file__).resolve().parents[1] / "build" / "test-roofline-temp"
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as temp:
            profile = Path(temp)
            (profile / "ncu" / "cuda-tiled").mkdir(parents=True)
            (profile / "ncu" / "cuda-tiled" / "report-values.stdout.txt").write_text(NCU_DETAILS, encoding="utf-8")
            (profile / "profile_summary.json").write_text(json.dumps({"n": 1024, "runs": [
                {"tool": "ncu", "variant": "cuda-tiled",
                 "report_export": {"status": "completed", "stdout": "report-values.stdout.txt"}},
                {"tool": "ncu", "variant": "cuda-basic", "report_export": {"status": "failed"}}]}), encoding="utf-8")
            n, measured = load_measured(profile)
            self.assertEqual(n, 1024)
            self.assertEqual(set(measured), {"cuda-tiled"})


if __name__ == "__main__":
    unittest.main()
