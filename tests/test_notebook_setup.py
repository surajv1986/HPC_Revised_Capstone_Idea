"""Exercise the actual notebook entry cell with isolated Kaggle-style mounts."""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from package_source import create_package


class KaggleInputTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.inputs = self.base / "input"
        self.work = self.base / "working"
        self.work.mkdir()
        self.inputs.mkdir()
        self.zip = self.inputs / "hpc_source.zip"
        create_package(ROOT, self.zip)
        def find_source_cell(nb_path):
            doc = json.loads(nb_path.read_bytes())
            matches = [c for c in doc["cells"] if c.get("cell_type") == "code" and "source_manifest.json" in "".join(c.get("source", []))]
            self.assertEqual(len(matches), 1, f"Expected 1 source setup cell in {nb_path.name}")
            return matches[0]

        self.nb_paths = sorted((ROOT / "notebooks").glob("*.ipynb"))
        self.cells = [find_source_cell(p) for p in self.nb_paths]
        self.assertEqual(len(self.cells), 3)
        # Check the two original Kaggle GPU notebooks remain identical
        gpu_cells = [find_source_cell(p) for p in self.nb_paths if "TPU" not in p.name]
        self.assertEqual(len(gpu_cells), 2)
        self.assertEqual(gpu_cells[0]["source"], gpu_cells[1]["source"])

    def run_cell(self, selected=None, cell_index=0):
        code = "".join(self.cells[cell_index]["source"])
        code = (
            code.replace('Path("/kaggle/input")', 'inputs')
                .replace('Path("/kaggle/working")', 'work')
                .replace('Path(os.environ.get("HPC_INPUT_ROOT", "/kaggle/input"))', 'inputs')
                .replace('Path(os.environ.get("HPC_WORK_ROOT", "/kaggle/working"))', 'work')
        )
        if selected:
            code = code.replace('SOURCE_INPUT = ""', "SOURCE_INPUT = " + repr(str(selected)))
        state = {"inputs": self.inputs, "work": self.work}
        previous = Path.cwd()
        try:
            with patch.dict(os.environ), contextlib.redirect_stdout(io.StringIO()):
                exec(compile(code, "<notebook source cell>", "exec"), state)
        finally:
            os.chdir(previous)
        return state

    def test_zip_folder_selection_rerun_and_handoff(self):
        tpu_idx = next(i for i, p in enumerate(self.nb_paths) if "TPU" in p.name)
        first = self.run_cell(cell_index=tpu_idx)
        folder = self.inputs / "expanded"
        with zipfile.ZipFile(self.zip) as archive:
            archive.extractall(folder)
        with self.assertRaisesRegex(ValueError, "Set SOURCE_INPUT"):
            self.run_cell()
        second = self.run_cell(folder)
        self.assertNotEqual(first["SOURCE_ROOT"], second["SOURCE_ROOT"])
        self.assertTrue(first["SOURCE_ROOT"].is_dir())
        for state in (first, second):
            record = json.loads((state["RUN_ROOT"] / "source_identity.json").read_bytes())
            snapshot = state["snapshot"]
            self.assertEqual(record["snapshot_sha256"], hashlib.sha256(snapshot.read_bytes()).hexdigest())
            with zipfile.ZipFile(snapshot) as saved:
                manifest = json.loads(saved.read("source_manifest.json"))
                for name, digest in manifest["files"].items():
                    self.assertEqual(hashlib.sha256(saved.read(name)).hexdigest(), digest)
        (folder / "CMakeLists.txt").write_text("changed")
        with self.assertRaisesRegex(ValueError, "Source hash mismatch"):
            self.run_cell(folder)
        self.assertEqual(set(self.work.iterdir()), {s[k] for s in (first, second) for k in ("RUN_ROOT", "SOURCE_ROOT")})

    def test_path_traversal_rejected(self):
        folder = self.inputs / "expanded"
        with zipfile.ZipFile(self.zip) as archive:
            archive.extractall(folder)
        manifest = folder / "source_manifest.json"
        value = json.loads(manifest.read_bytes())
        value["files"]["../outside.py"] = "0" * 64
        manifest.write_text(json.dumps(value))
        with self.assertRaisesRegex(ValueError, "Invalid manifest path"):
            self.run_cell(folder)
        self.assertFalse(list(self.work.iterdir()))
