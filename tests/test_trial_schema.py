import csv
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from common import CSV_FIELDS, DEVICE_FIELDS, LEGACY_CSV_FIELDS, read_trials, write_trials


class DeviceTimingSchemaTests(unittest.TestCase):
    def test_new_and_historical_timings(self):
        row = dict.fromkeys(CSV_FIELDS, "")
        row.update(variant="cuda-multi", n="17", trial="1", tile="16", input_hash="fixture",
                   validation_passed="true", atol=".001", rtol=".001", relative_frobenius_error="0",
                   max_abs_error="0", kernel_ms="1", operation_ms="3", resident_makespan_ms="2",
                   device0_kernel_ms=".8", device1_kernel_ms="1", active_device_count="2",
                   device_set_id="GPU-0+GPU-1")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "timings.csv"
            write_trials(path, [row])
            self.assertEqual(read_trials(path), [row])
            for replacement in ({"resident_makespan_ms": "nan"}, {"device1_kernel_ms": ""},
                                {"active_device_count": "1"}, {"device_set_id": ""}):
                write_trials(path, [{**row, **replacement}])
                with self.assertRaises(ValueError):
                    read_trials(path)
            old = {k: v for k, v in row.items() if k not in DEVICE_FIELDS}
            write_trials(path, [old])
            with path.open(newline="") as stream:
                self.assertEqual(csv.DictReader(stream).fieldnames, list(LEGACY_CSV_FIELDS))
            self.assertEqual(read_trials(path), [old])
