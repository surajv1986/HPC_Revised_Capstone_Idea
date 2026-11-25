"""Reject unusable standalone CPU locality measurements before aggregation."""
from __future__ import annotations

import csv
import contextlib
import json
from pathlib import Path
import sys
import shutil
import unittest
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_cpu_locality import validate_artifacts, summarise


class CpuLocalityEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.temp_root = Path(__file__).resolve().parents[1] / "build-cpu-locality-runner-tests"
        self.temp_root.mkdir(parents=True, exist_ok=True)

    @contextlib.contextmanager
    def directory(self):
        # Ordinary inherited ACLs also work in restricted Windows runtimes where
        # tempfile's private-directory ACL can prevent the child from reopening.
        directory = (self.temp_root / uuid.uuid4().hex).resolve()
        self.assertTrue(directory.is_relative_to(self.temp_root.resolve()))
        directory.mkdir()
        try:
            yield directory
        finally:
            self.assertTrue(directory.is_relative_to(self.temp_root.resolve()))
            shutil.rmtree(directory)

    def artifacts(self, directory, workers, duration="10", passed="true"):
        trial = {"mode": "omp", "variant": "blocked", "n": "4", "block": "2", "threads_requested": "2",
                 "threads_actual": "2", "trial": "1", "compute_ms": duration, "input_hash": "same",
                 "validation_passed": passed, "max_abs_error": "0", "relative_frobenius_error": "0"}
        for name, rows in (("timings.csv", [trial]), ("per_thread.csv", workers)):
            with (directory / name).open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        (directory / "metadata.json").write_text('{"status":"complete","trial_count":1}', encoding="utf-8")
        (directory / "validation.json").write_text('{"passed":true}', encoding="utf-8")

    def workers(self):
        return [{"trial": "1", "thread_id": str(i), "duration_ms": str(2 + i), "row_begin": str(2 * i),
                 "row_end": str(2 * i + 2), "rows": "2", "threads_actual": "2"} for i in range(2)]

    def test_missing_duplicate_overlapping_worker_records_are_rejected(self):
        for kind in ("missing", "duplicate", "overlap", "nan", "failed"):
            with self.subTest(kind=kind), self.directory() as temporary:
                directory = Path(temporary); workers = self.workers()
                if kind == "missing": workers = workers[:1]
                if kind == "duplicate": workers[1]["thread_id"] = "0"
                if kind == "overlap": workers[1].update(row_begin="1", row_end="3")
                self.artifacts(directory, workers, duration="nan" if kind == "nan" else "10", passed="false" if kind == "failed" else "true")
                with self.assertRaises(ValueError): validate_artifacts(directory, 1)

    def test_summary_uses_raw_median_iqr_and_observed_worker_imbalance(self):
        with self.directory() as temporary:
            directory = Path(temporary); self.artifacts(directory, self.workers())
            trials, workers, _ = validate_artifacts(directory, 1)
        rows, worker_rows = [], []
        for trial, duration in enumerate((10, 12, 14, 16, 18), 1):
            rows.append({**trials[0], "compute_ms": str(duration), "trial": str(trial), "sweep": 1, "configuration": "one"})
            worker_rows.extend({**worker, "trial": str(trial), "configuration": "one", "sweep": 1} for worker in workers)
        record = summarise(rows, worker_rows)[0]
        self.assertEqual(record["median_ms"], 14)
        self.assertEqual(record["iqr_ms"], 4)
        self.assertEqual(record["median_worker_max_over_min"], 1.5)


if __name__ == "__main__":
    unittest.main()
