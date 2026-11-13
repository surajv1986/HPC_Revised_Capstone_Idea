"""Acceptance checks for traffic evidence, timing scopes, reports and archives."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from archive_results import archive, verify
from plot_results import summarise
from report_results import configuration_count, numeric_summary, render
from roofline import analyse, load_measured, parse_ncu_details, roof
from test_tools import trial


IDENTITY = {"variant": "cuda-tiled", "n": 1024, "tile": 16, "seed": 42, "input_hash": "input",
            "source_tree_sha256": "source", "binary_sha256": "binary", "device_id": "GPU-A"}
HEADER = '"ID","Device","Kernel Name","Metric Name","Metric Unit","Metric Value"\n'


def counters(read="100", write="20", unit="byte", launch="0"):
    return HEADER + f'"{launch}","0","tiled_matmul(float*)","dram__bytes_read.sum","{unit}","{read}"\n' + (
        f'"{launch}","0","tiled_matmul(float*)","dram__bytes_write.sum","byte","{write}"\n' if write is not None else "")


class TrafficAcceptanceTests(unittest.TestCase):
    def load(self, directory, text=None, **changes):
        path = Path(directory)
        target = path / "ncu" / "cuda-tiled"
        target.mkdir(parents=True, exist_ok=True)
        (target / "values.txt").write_text(text or counters(), encoding="utf-8")
        record = {"tool": "ncu", "variant": "cuda-tiled", "status": "completed", "validation_passed": True,
                  "capture_scope": "kernel", "launch_count": 1, "kernel_marker": "tiled_matmul", "identity": IDENTITY,
                  "expected_devices": [0],
                  "report_export": {"status": "completed", "stdout": "values.txt"}, **changes}
        (path / "profile_summary.json").write_text(json.dumps({"n": 1024, "runs": [record]}), encoding="utf-8")
        return load_measured(path)

    def test_rejects_missing_counter_denied_parent_and_incomplete_identity(self):
        for text, changes in ((counters(write=None), {}), (None, {"status": "permission_denied"}),
                              (None, {"identity": {"n": 1024}}), (None, {"launch_count": 2})):
            with self.subTest(changes=changes), tempfile.TemporaryDirectory() as directory:
                _, measured = self.load(directory, text, **changes)
                self.assertFalse(measured["cuda-tiled"]["accepted"])
                self.assertEqual(measured["cuda-tiled"]["metrics"], {})
        with tempfile.TemporaryDirectory() as directory:
            _, measured = self.load(directory, expected_devices=[1])
            self.assertFalse(measured["cuda-tiled"]["accepted"])

    def test_rejects_bad_units_negative_nonfinite_duplicate_and_multiple_launches(self):
        texts = [counters(unit="sectors"), counters(read="-1"), counters(write="nan"),
                 counters() + counters().splitlines(True)[1],
                 counters() + counters(launch="1").splitlines(True)[1]]
        for text in texts:
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_ncu_details(text)

    def test_matching_identity_accepts_pair_mismatch_never_attaches_and_cpu_has_no_gpu_roof(self):
        with tempfile.TemporaryDirectory() as directory:
            n, measured = self.load(directory)
        rows = [{"variant": "cuda-tiled", "n": "1024", "tile": "16", "seed": "42", "input_hash": "input",
                 "device_set_id": "GPU-A", "median_ms": "2", "timing_scope": "gpu_kernel"},
                {"variant": "serial", "n": "1024", "tile": "", "median_ms": "100", "timing_scope": "cpu_compute"}]
        metadata = {"source_tree": {"sha256": "source"}, "binary_sha256": "binary"}
        output = analyse(rows, n, measured, 8100, 300, metadata, "GPU-A")
        self.assertEqual(output[0]["measured_dram_bytes"], 120)
        self.assertEqual(output[0]["measurement_status"], "accepted")
        self.assertEqual(output[1]["bound_at_model_ai_gflops"], "")
        self.assertEqual(8100 / 300, 27)
        self.assertEqual(roof(4, 8100, 300), 1200)
        for key, value in (("input_hash", "other"), ("device_set_id", "GPU-B"), ("tile", "32")):
            changed = [{**rows[0], key: value}]
            self.assertEqual(analyse(changed, n, measured, None, None, metadata)[0]["measurement_status"], "unavailable")
        self.assertEqual(analyse([{**rows[0], "n": "2048"}], n, measured, None, None, metadata)[0]["measurement_status"], "unavailable")
        # Keep the profiled size even when a larger benchmark dimension exists.
        self.assertEqual([r["n"] for r in analyse([rows[0], {**rows[0], "n": "2048"}], n, measured, None, None, metadata)], [1024, 2048])


class TimingAndReportTests(unittest.TestCase):
    def test_multi_legacy_max_has_no_aggregate_throughput_or_scaling(self):
        rows = [trial("cuda-tiled", time=2), trial("cuda-multi", time=1)]
        output = summarise(rows)
        multi = next(r for r in output if r["variant"] == "cuda-multi" and r["timing_scope"] == "gpu_max_device_interval")
        self.assertEqual((multi["gflops"], multi["speedup"], multi["parallel_efficiency"]), ("", "", ""))

    def test_multi_scaling_uses_matched_host_makespan_and_actual_devices(self):
        single = {**trial("cuda-tiled", time=1), "resident_makespan_ms": "10", "device0_kernel_ms": "1",
                  "active_device_count": "1", "device_set_id": "GPU-A"}
        multi = {**trial("cuda-multi", time=.5), "resident_makespan_ms": "8", "device0_kernel_ms": ".4", "device1_kernel_ms": ".5",
                 "active_device_count": "2", "device_set_id": "GPU-A+GPU-B"}
        output = summarise([single, multi])
        record = next(r for r in output if r["variant"] == "cuda-multi" and r["timing_scope"] == "gpu_resident_makespan")
        self.assertEqual(record["speedup"], 1.25)
        self.assertEqual(record["parallel_efficiency"], .625)
        wrong = summarise([{**single, "device_set_id": "GPU-C"}, multi])
        self.assertEqual(next(r for r in wrong if r["variant"] == "cuda-multi" and r["timing_scope"] == "gpu_resident_makespan")["speedup"], "")
        with self.assertRaises(ValueError):
            summarise([single, {**single, "trial": "2", "device_set_id": "GPU-B"}])

    def test_report_count_does_not_count_gpu_scopes_as_configurations(self):
        rows = [trial(), trial("omp"), trial("cuda-basic"), trial("cuda-tiled")]
        summary = summarise(rows)
        self.assertEqual(len(summary), 6)
        self.assertEqual(configuration_count(summary), 4)
        text = render(summary, {}, {"campaign": "test", "configuration_count": 4, "measured_trial_count": 4}, False)
        self.assertIn("4 configurations", text.replace("**", ""))
        self.assertIn("not independently verified", text)
        old = numeric_summary([{**summary[-1], "variant": "cuda-multi", "timing_scope": "gpu_kernel"}])[0]
        self.assertEqual(old["gflops"], "")


class ArchiveAcceptanceTests(unittest.TestCase):
    def test_hashes_excluded_external_inputs_preserves_failures_and_detects_tampering(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); source = root / "run"; source.mkdir()
            (source / "stage.json").write_text('{"status":"failed"}', encoding="utf-8")
            (source / "A.f32").write_bytes(b"external dataset matrix")
            dest = archive(source, "test", root / "evidence", 1024, [])
            manifest = json.loads((dest / "MANIFEST.json").read_text())
            self.assertEqual(manifest["observed_statuses"]["stage.json"], "failed")
            self.assertEqual(len(manifest["excluded"][0]["sha256"]), 64)
            self.assertNotIn("regenerated from the recorded seed", manifest["input_policy"])
            self.assertEqual(verify(dest), 1)
            (dest / "campaign" / "stage.json").write_text("tampered")
            with self.assertRaises(ValueError):
                verify(dest)

    def test_rejects_nested_destination_and_duplicate_extra_names_before_writing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); source = root / "run"; source.mkdir()
            (source / "metadata.json").write_text("{}")
            with self.assertRaises(ValueError):
                archive(source, "inside", source, 1024, [])
            (root / "a").mkdir(); (root / "b").mkdir()
            for parent in ("a", "b"):
                (root / parent / "same.txt").write_text(parent)
            with self.assertRaises(ValueError):
                archive(source, "extras", root / "evidence", 1024, [root / "a" / "same.txt", root / "b" / "same.txt"])
            self.assertFalse((root / "evidence" / "extras").exists())


if __name__ == "__main__":
    unittest.main()
