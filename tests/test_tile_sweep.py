import argparse
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_tile_sweep import accept_configuration, execute, integers, summarize


class TileStudyTests(unittest.TestCase):
    def test_scope_and_input_rejection_happen_before_execution(self):
        for value in ("8,8", "0,16", "8,a", ""):
            with self.assertRaises(argparse.ArgumentTypeError):
                integers(value)
        for replacement in ({"tiles": [8, 32]}, {"tiles": [4, 16]},
                            {"sizes": [8192]}, {"repeats": 0}, {"seed": -1}):
            args = argparse.Namespace(tiles=[8, 16, 32], sizes=[256], repeats=5,
                                      seed=42, timeout=180, binary="absent", output_dir=None)
            for key, value in replacement.items():
                setattr(args, key, value)
            with patch("run_tile_sweep.find_binary") as find:
                with self.assertRaises(ValueError):
                    execute(args)
                find.assert_not_called()

    def test_summary_keeps_kernel_and_offload_separate(self):
        rows = [dict(n="256", tile=str(tile), kernel_ms=str(time),
                     resident_makespan_ms=str(time * 2), operation_ms=str(time * 4))
                for tile, times in ((8, [3, 4, 5]), (16, [6, 8, 10]), (32, [12, 16, 20]))
                for time in times]
        summary = summarize(rows)
        self.assertEqual(len(summary), 9)
        kernel = next(r for r in summary if r["tile"] == 8 and r["timing_scope"] == "gpu_kernel")
        self.assertEqual(kernel["median_ms"], 4)
        self.assertEqual(kernel["iqr_ms"], 1)
        self.assertEqual(kernel["speedup_vs_tile16"], 2)
        offload = next(r for r in summary if r["tile"] == 8 and r["timing_scope"] == "gpu_transfer_inclusive")
        self.assertEqual(offload["median_ms"], 16)

    def test_rejects_changed_device_tile_and_incomplete_scope_validation(self):
        metadata = dict(mode="benchmark", variant="cuda-tiled", tile=8, n=33,
                        devices_active=1, device_id="GPU-fixture")
        validation = dict(passed=True, resident_validation_passed=True, operation_validation_passed=True,
                          resident_checked_outputs=2, operation_checked_outputs=2)
        row = dict(variant="cuda-tiled", n="33", tile="8", seed="42", trial="1",
                   input_hash="matched", device_set_id="GPU-fixture", atol=".001", rtol=".001")
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            for meta, valid, rows in (
                ({**metadata, "tile": 16}, validation, [row]),
                ({**metadata, "device_id": "GPU-other"}, validation, [row]),
                (metadata, {**validation, "resident_checked_outputs": 1}, [row]),
                (metadata, validation, [{**row, "input_hash": "wrong"}]),
                (metadata, validation, [row, row]),
            ):
                (output / "metadata.json").write_text(json.dumps(meta))
                (output / "validation.json").write_text(json.dumps(valid))
                with patch("run_tile_sweep.read_trials", return_value=rows), patch("run_tile_sweep.check_output") as check:
                    with self.assertRaises(ValueError):
                        accept_configuration(output, {"input_hash": "matched"}, 33, 8, 1, 42, "GPU-fixture")
                    check.assert_not_called()


if __name__ == "__main__":
    unittest.main()
