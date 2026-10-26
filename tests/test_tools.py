"""Tests for evidence acceptance and matched speedup calculations."""
from __future__ import annotations

import csv
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from common import CSV_FIELDS, read_trials, write_trials
from plot_results import summarise
from run_benchmarks import load_config


def trial(variant="serial", trial_id=1, time=10.0, input_hash="abc", p=1):
    row = dict.fromkeys(CSV_FIELDS, "")
    row.update(variant=variant, n="64", threads_requested=str(p), threads_actual=str(p),
               seed="42", input_hash=input_hash, trial=str(trial_id), validation_passed="true",
               max_abs_error="0.00001", relative_frobenius_error="0.000001", atol="0.001", rtol="0.001")
    if variant in ("serial", "omp"):
        row["cpu_ms"] = str(time)
    else:
        row.update(kernel_ms=str(time), operation_ms=str(time * 2), tile="16",
                   threads_actual="", threads_requested="")
    return row


class EvidenceTests(unittest.TestCase):
    def test_median_iqr_and_observed_thread_efficiency(self):
        rows = [trial(trial_id=i, time=t) for i, t in enumerate((10, 12, 14, 16, 18), 1)]
        rows += [trial("omp", i, t, p=2) for i, t in enumerate((5, 6, 7, 8, 9), 1)]
        result = next(r for r in summarise(rows) if r["variant"] == "omp")
        self.assertEqual(result["median_ms"], 7)
        self.assertEqual(result["iqr_ms"], 2)
        self.assertEqual(result["speedup"], 2)
        self.assertEqual(result["parallel_efficiency"], 1)

    def test_input_hash_mismatch_has_no_speedup(self):
        result = summarise([trial(), trial("omp", input_hash="different", p=2)])
        self.assertEqual(next(r for r in result if r["variant"] == "omp")["speedup"], "")

    def test_gpu_scopes_use_different_baselines(self):
        result = summarise([trial(time=20), trial("cuda-basic", time=4), trial("cuda-tiled", time=2)])
        kernel = next(r for r in result if r["variant"] == "cuda-tiled" and r["timing_scope"] == "gpu_kernel")
        total = next(r for r in result if r["variant"] == "cuda-tiled" and r["timing_scope"] == "gpu_transfer_inclusive")
        self.assertEqual(kernel["speedup"], 2)
        self.assertEqual(total["speedup"], 5)

    def test_duplicate_trials_are_rejected(self):
        with self.assertRaises(ValueError):
            summarise([trial(), trial()])

    def test_failed_and_nonfinite_trials_are_rejected(self):
        temp_root = Path(__file__).resolve().parents[1] / "build" / "test-tools-temp"
        temp_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temp_root) as directory:
            path = Path(directory) / "benchmark.csv"
            for changes in ({"validation_passed": "false"}, {"cpu_ms": "nan"}, {"cpu_ms": "0"}):
                write_trials(path, [{**trial(), **changes}])
                with self.assertRaises(ValueError):
                    read_trials(path)

    def test_changed_observed_threads_are_rejected(self):
        first = trial("omp", p=4)
        second = {**trial("omp", trial_id=2, p=4), "threads_actual": "2"}
        with self.assertRaises(ValueError):
            summarise([first, second])

    def test_frozen_core_has_28_max_configurations(self):
        config = load_config(Path(__file__).resolve().parents[1] / "configs" / "core.json")
        self.assertEqual(len(config["sizes"]) * (1 + len(config["threads"]) + 2), 28)
        self.assertEqual(config["repeats"], 5)


if __name__ == "__main__":
    unittest.main()
