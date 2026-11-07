"""Tests for copying committed raw evidence out of a gitignored campaign directory."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from archive_results import archive


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[1] / "build" / "test-archive-temp"
        root.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=root)
        self.base = Path(self.temp.name)
        self.run = self.base / "run"
        (self.run / "benchmark" / "references" / "n64").mkdir(parents=True)
        (self.run / "benchmark" / "plots" / ".matplotlib-cache").mkdir(parents=True)
        (self.run / "stage.json").write_text('{"status": "complete"}', encoding="utf-8")
        (self.run / "benchmark" / "benchmark.csv").write_text("variant,n\nserial,64\n", encoding="utf-8")
        (self.run / "benchmark" / "references" / "n64" / "A.f32").write_bytes(b"\0" * 64)
        (self.run / "benchmark" / "plots" / ".matplotlib-cache" / "font.json").write_text("{}", encoding="utf-8")
        (self.run / "big.log").write_bytes(b"x" * 2048)

    def tearDown(self):
        self.temp.cleanup()

    def test_copies_small_files_and_lists_exclusions(self):
        destination = archive(self.run, "pilot-test", self.base / "evidence", 1024, [])
        manifest = json.loads((destination / "MANIFEST.json").read_text(encoding="utf-8"))
        copied = {f["path"] for f in manifest["files"]}
        self.assertEqual(copied, {"campaign/stage.json", "campaign/benchmark/benchmark.csv"})
        self.assertEqual({e["path"] for e in manifest["excluded"]}, {"benchmark/references/n64/A.f32", "big.log"})
        self.assertTrue((destination / "campaign" / "benchmark" / "benchmark.csv").is_file())

    def test_rejects_incomplete_runs_existing_labels_and_bad_labels(self):
        archive(self.run, "once", self.base / "evidence", 1024, [])
        with self.assertRaises(ValueError):
            archive(self.run, "once", self.base / "evidence", 1024, [])
        with self.assertRaises(ValueError):
            archive(self.run, "../escape", self.base / "evidence", 1024, [])
        (self.run / "stage.json").write_text('{"status": "failed"}', encoding="utf-8")
        with self.assertRaises(ValueError):
            archive(self.run, "failed-run", self.base / "evidence", 1024, [])


if __name__ == "__main__":
    unittest.main()
