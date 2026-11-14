"""Execute both notebook workflows with fake children to verify retained reruns.

No compiler, GPU or notebook server is started. The real helper, stage consumer,
plot display and archive cells run against isolated files and a fake Popen.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
import zipfile


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ("Kaggle_HPC_Runbook.ipynb", "Kaggle_HPC_Runbook_2GPU.ipynb")
PLOTS = ("runtime_by_size.png", "cpu_scaling.png", "gpu_timing_breakdown.png",
         "gpu_tiling_speedup.png", "numerical_error.png")


def notebook_cells(name):
    document = json.loads((ROOT / "notebooks" / name).read_bytes())
    return ["".join(cell["source"]) for cell in document["cells"] if cell["cell_type"] == "code"]


def select_cell(cells, marker):
    matches = [cell for cell in cells if marker in cell]
    if len(matches) != 1:
        raise AssertionError(f"Expected one actual notebook cell containing {marker!r}, got {len(matches)}")
    return matches[0]


class FakeProcess:
    def __init__(self, output, code=0):
        self.stdout = io.StringIO(output)
        self.returncode = code

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def wait(self):
        return self.returncode


class FakeCommands:
    """Model the external stage interface while inspecting state at launch time."""
    def __init__(self, test, namespace, multi):
        self.test, self.state, self.multi = test, namespace, multi
        self.calls = []
        self.fail_next = None
        self.interrupt_python_tests = False
        self.attempt = 0

    @staticmethod
    def write(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding="utf-8")

    def __call__(self, command, **kwargs):
        command = list(map(str, command))
        self.test.assertEqual(Path(kwargs.get("cwd", "")), self.state["SOURCE_ROOT"],
                              "Children must run in the source tree after archive changes cwd")
        record = {"command": command, "cwd": Path(kwargs["cwd"])}
        self.calls.append(record)
        if "--output-dir" not in command:
            self.test.assertIn("unittest", command)
            record = self.state["stage_directory"]("build") / "python_tests.json"
            self.test.assertEqual(json.loads(record.read_text())["status"], "running")
            if self.interrupt_python_tests:
                self.interrupt_python_tests = False
                raise KeyboardInterrupt("injected test interruption")
            if self.fail_next == "python-tests":
                self.fail_next = None
                return FakeProcess("Injected Python suite failure\n", 7)
            return FakeProcess("Fake Python suite completed\n")
        self.attempt += 1
        output = Path(command[command.index("--output-dir") + 1])
        index = self.state["RUN_ROOT"] / "stage_paths.json"
        # This assertion runs before the fake child creates any output or fails.
        paths = json.loads(index.read_text(encoding="utf-8"))
        folder = next((name for name, relative in paths.items()
                       if self.state["RUN_ROOT"] / relative == output), None)
        self.test.assertIsNotNone(folder, "Persist the attempted directory before launching its child")
        self.test.assertFalse(Path(paths[folder]).is_absolute())
        self.test.assertEqual(os.environ[f"HPC_{folder.upper()}_DIR"], str(output))
        self.test.assertFalse(output.exists(), "Every child needs a fresh evidence directory")
        self.test.assertEqual("--multi-gpu" in command, self.multi)
        output.mkdir(parents=True)
        stage = command[2] if Path(command[1]).name == "kaggle_run.py" else "profile"
        record.update(output=output, folder=folder, stage=stage)
        failed = self.fail_next == stage
        if failed:
            self.fail_next = None
        status = "failed" if failed else "complete"
        if stage != "profile":
            self.write(output / "stage.json", {"stage": stage, "status": status, "attempt": self.attempt})
        (output / "child.log").write_text(f"{stage} attempt {self.attempt}: {status}\n", encoding="utf-8")
        if failed:
            return FakeProcess("Injected child failure; partial evidence retained\n", 7)
        value = {"status": status, "attempt": self.attempt}
        if stage == "doctor":
            self.write(output / "doctor.json", {**value, "gpus": [{"index": i} for i in range(2 if self.multi else 1)],
                       "detected_cuda_architecture": "75", "permitted_cpu_count": 4,
                       "ready_for_requested_build": True})
        elif stage == "build":
            binary = self.state["BINARY"]
            binary.parent.mkdir(parents=True, exist_ok=True)
            binary.write_bytes(f"fake binary attempt {self.attempt}".encode())
            self.write(output / "build_summary.json", {**value, "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest()})
        elif stage == "validate":
            self.write(output / "checks/validation_summary.json", {**value, "check_count": 45 if self.multi else 36})
        elif stage in ("pilot", "core"):
            configs = (21 if self.multi else 18) if stage == "pilot" else (28 if self.multi else 24)
            self.write(output / "benchmark/metadata.json", {**value, "completed_configurations": configs,
                       "trial_count": configs * (3 if stage == "pilot" else 5)})
            plots = output / "benchmark/plots"
            plots.mkdir(parents=True)
            (plots / "summary.csv").write_text(f"attempt\n{self.attempt}\n", encoding="utf-8")
            for name in PLOTS:
                (plots / name).write_bytes(b"fake plot; display is mocked")
        elif stage == "profile":
            self.write(output / "profile_summary.json", {**value, "gpu_profiler_evidence_available": ["nsys"],
                       "gpu_sanitizer_checks_complete": False, "bottleneck_requirement": "Inspect actual captures",
                       "correctness_blocker": False})
        else:
            raise AssertionError(f"Unexpected fake stage: {stage}")
        return FakeProcess(f"Fake {stage} completed in {output}\n")


class NotebookRerunTests(unittest.TestCase):
    @contextlib.contextmanager
    def workflow(self, name):
        parent = ROOT / "build" / "test-notebook-reruns"
        parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=parent) as temporary:
            base = Path(temporary)
            source, work, run = base / "source", base / "working", base / "working/campaign"
            (source / "scripts").mkdir(parents=True)
            run.mkdir(parents=True)
            reproduction = run / "reproduction"
            reproduction.mkdir()
            namespace = {"SOURCE_ROOT": source, "RUN_ROOT": run, "WORK": work, "reproduction": reproduction,
                         "Path": Path, "json": json, "os": os, "subprocess": subprocess, "sys": sys,
                         "shutil": shutil, "zipfile": zipfile, "hashlib": hashlib}
            cells = notebook_cells(name)
            fake = FakeCommands(self, namespace, "2GPU" in name)
            displayed = []
            module = types.ModuleType("IPython.display")
            module.display = displayed.append
            module.Image = lambda *, filename: ("image", filename)
            module.FileLink = lambda filename: ("file", filename)
            package = types.ModuleType("IPython")
            package.display = module
            previous = Path.cwd()
            try:
                with patch.dict(os.environ), patch.dict(sys.modules, {"IPython": package, "IPython.display": module}), \
                        patch.object(subprocess, "Popen", side_effect=fake), contextlib.redirect_stdout(io.StringIO()):
                    os.chdir(source)
                    yield namespace, fake, displayed, cells
            finally:
                os.chdir(previous)

    @staticmethod
    def execute(code, state):
        exec(compile(code, "<actual notebook cell>", "exec"), state)

    def test_attempts_survive_failure_and_helper_reexecution(self):
        for name in NOTEBOOKS:
            with self.subTest(notebook=name), self.workflow(name) as (state, fake, _, cells):
                helper = select_cell(cells, "def run_stage")
                self.execute(helper, state)
                self.assertEqual(state["stage_directory"]("not-run"), state["RUN_ROOT"] / "not-run")
                first = state["run_stage"]("validate", "validation")
                self.assertEqual(first, state["RUN_ROOT"] / "validation")
                first_record = (first / "checks/validation_summary.json").read_bytes()
                state["MAX_THREADS"] = 2
                second = state["run_stage"]("validate", "validation")
                second_record = (second / "checks/validation_summary.json").read_bytes()
                self.assertEqual(second, state["RUN_ROOT"] / "validation-2")
                self.assertEqual(fake.calls[-1]["command"][-2:], ["--max-threads", "2"])
                fake.fail_next = "validate"
                with self.assertRaises(subprocess.CalledProcessError):
                    state["run_stage"]("validate", "validation")
                failed = state["stage_directory"]("validation")
                self.assertEqual(failed, state["RUN_ROOT"] / "validation-3")
                self.assertEqual(json.loads((failed / "stage.json").read_text())["status"], "failed")
                self.assertEqual((first / "checks/validation_summary.json").read_bytes(), first_record)
                self.assertEqual((second / "checks/validation_summary.json").read_bytes(), second_record)
                os.environ["HPC_VALIDATION_DIR"] = "stale export from an earlier cell"
                self.execute(helper, state)
                self.assertEqual(state["stage_directory"]("validation"), failed)
                self.assertEqual(state["stage_directory"]("preflight"), state["RUN_ROOT"] / "preflight-2")
                self.assertEqual(os.environ["HPC_VALIDATION_DIR"], str(failed))

    def test_fresh_names_preserve_existing_files_and_directories(self):
        for name in NOTEBOOKS:
            with self.subTest(notebook=name), self.workflow(name) as (state, _, __, cells):
                self.execute(select_cell(cells, "def run_stage"), state)
                folder = state["RUN_ROOT"] / "core"
                self.assertEqual(state["fresh_output"](folder), folder)
                folder.mkdir()
                folder.with_name("core-2").mkdir()
                self.assertEqual(state["fresh_output"](folder), folder.with_name("core-3"))
                archive = state["WORK"] / "campaign.zip"
                archive.write_bytes(b"preserve first archive")
                archive.with_name("campaign-2.zip").write_bytes(b"preserve second archive")
                self.assertEqual(state["fresh_output"](archive), archive.with_name("campaign-3.zip"))
                self.assertEqual(archive.read_bytes(), b"preserve first archive")

    def test_consumers_and_plot_display_follow_latest_attempt(self):
        for name in NOTEBOOKS:
            with self.subTest(notebook=name), self.workflow(name) as (state, fake, displayed, cells):
                self.execute(select_cell(cells, "def run_stage"), state)
                build = select_cell(cells, 'run_stage("build", "build")')
                validation = select_cell(cells, 'run_stage("validate", "validation")')
                pilot = select_cell(cells, 'run_stage("pilot", "pilot")')
                core = select_cell(cells, "RUN_CORE = False").replace("RUN_CORE = False", "RUN_CORE = True", 1)
                profile = select_cell(cells, "profile_command =")
                for _ in range(2):
                    for code in (build, validation, pilot, core, profile):
                        self.execute(code, state)
                self.assertEqual(state["validation"]["attempt"], json.loads(
                    (state["RUN_ROOT"] / "validation-2/checks/validation_summary.json").read_text())["attempt"])
                self.assertEqual(state["pilot_dir"], state["RUN_ROOT"] / "pilot-2/benchmark")
                self.assertEqual(state["core_dir"], state["RUN_ROOT"] / "core-2/benchmark")
                self.assertEqual(state["core_metadata"]["attempt"], json.loads(
                    (state["RUN_ROOT"] / "core-2/benchmark/metadata.json").read_text())["attempt"])
                self.assertEqual(state["profile_summary"]["attempt"], json.loads(
                    (state["RUN_ROOT"] / "profiles-2/profile_summary.json").read_text())["attempt"])
                # A plot-only rerun must not depend on the old pilot_dir variable.
                state["pilot_dir"] = state["RUN_ROOT"] / "pilot/benchmark"
                self.execute(select_cell(cells, "from IPython.display import display, Image"), state)
                self.assertEqual(len(displayed), len(PLOTS))
                self.assertTrue(all(Path(filename).parent == state["RUN_ROOT"] / "pilot-2/benchmark/plots"
                                    for kind, filename in displayed if kind == "image"))
                self.assertEqual(len([r for r in fake.calls if r.get("stage") == "profile"]), 2)

    def test_archive_snapshots_keep_failed_latest_attempt_and_source_cwd(self):
        for name in NOTEBOOKS:
            with self.subTest(notebook=name), self.workflow(name) as (state, fake, displayed, cells):
                self.execute(select_cell(cells, "def run_stage"), state)
                build = select_cell(cells, 'run_stage("build", "build")')
                self.execute(build, state)
                first_core = state["run_stage"]("core", "core")
                archive_cell = select_cell(cells, "from IPython.display import FileLink, display")
                self.execute(archive_cell, state)
                first = state["archive_file"]
                first_bytes = first.read_bytes()
                self.assertEqual(Path.cwd(), state["WORK"])
                # This build and unittest call now run after the notebook changed cwd.
                self.execute(build, state)
                fake.fail_next = "core"
                with self.assertRaises(subprocess.CalledProcessError):
                    state["run_stage"]("core", "core")
                failed = state["stage_directory"]("core")
                self.assertEqual(failed, state["RUN_ROOT"] / "core-2")
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    self.execute(archive_cell, state)
                second = state["archive_file"]
                self.assertNotEqual(first, second)
                self.assertEqual(first.read_bytes(), first_bytes)
                self.assertIn(str(failed), output.getvalue())
                self.assertIn("Stage status: failed", output.getvalue())
                self.assertIn("no record for this attempt", output.getvalue())
                with zipfile.ZipFile(first) as old, zipfile.ZipFile(second) as latest:
                    self.assertEqual(json.loads(old.read("stage_paths.json"))["core"], "core")
                    self.assertEqual(json.loads(latest.read("stage_paths.json"))["core"], "core-2")
                    self.assertEqual(json.loads(latest.read("core/stage.json"))["status"], "complete")
                    self.assertEqual(json.loads(latest.read("core-2/stage.json"))["status"], "failed")
                    self.assertIn("core/benchmark/metadata.json", latest.namelist())
                    self.assertIn("core-2/child.log", latest.namelist())
                    self.assertNotIn("core-2/benchmark/metadata.json", latest.namelist())
                    self.assertNotEqual(old.read("reproduction/matmul_bench"), latest.read("reproduction/matmul_bench"))
                self.assertEqual(json.loads((first_core / "stage.json").read_text())["status"], "complete")
                self.assertEqual(len([r for r in displayed if r[0] == "file"]), 2)

    def test_new_campaign_clears_stage_exports_without_removing_old_campaign(self):
        for name in NOTEBOOKS:
            with self.subTest(notebook=name):
                with tempfile.TemporaryDirectory() as temporary:
                    base = Path(temporary)
                    inputs, work = base / "input", base / "working"
                    expanded = inputs / "source"
                    expanded.mkdir(parents=True)
                    work.mkdir()
                    files = {}
                    for relative in ("CMakeLists.txt", "requirements.txt", "scripts/kaggle_run.py",
                                     "src/gpu_multi.cu", "include/gpu_multi.hpp"):
                        path = expanded / relative
                        path.parent.mkdir(parents=True, exist_ok=True)
                        data = f"fixture source: {relative}\n".encode()
                        path.write_bytes(data)
                        files[relative] = hashlib.sha256(data).hexdigest()
                    (expanded / "source_manifest.json").write_text(json.dumps({"schema_version": 1,
                        "source_commit": "fixture", "packaged_files_dirty": False, "files": files}), encoding="utf-8")
                    cells = notebook_cells(name)
                    code = select_cell(cells, 'SOURCE_INPUT = ""').replace('Path("/kaggle/input")', "inputs")
                    code = code.replace('Path("/kaggle/working")', "work")
                    state = {"inputs": inputs, "work": work}
                    previous = Path.cwd()
                    try:
                        with patch.dict(os.environ), contextlib.redirect_stdout(io.StringIO()):
                            self.execute(code, state)
                            old_run, old_source = state["RUN_ROOT"], state["SOURCE_ROOT"]
                            (old_run / "stage_paths.json").write_text('{"core":"core-3"}', encoding="utf-8")
                            for folder in ("preflight", "build", "validation", "pilot", "core", "profiles"):
                                os.environ[f"HPC_{folder.upper()}_DIR"] = str(old_run / folder)
                            self.execute(code, state)
                            self.assertNotEqual(state["RUN_ROOT"], old_run)
                            self.assertNotEqual(state["SOURCE_ROOT"], old_source)
                            self.assertEqual(os.environ["HPC_RUN_DIR"], str(state["RUN_ROOT"]))
                            self.assertEqual(os.environ["HPC_SOURCE_DIR"], str(state["SOURCE_ROOT"]))
                            for folder in ("preflight", "build", "validation", "pilot", "core", "profiles"):
                                self.assertNotIn(f"HPC_{folder.upper()}_DIR", os.environ)
                            self.assertFalse((state["RUN_ROOT"] / "stage_paths.json").exists())
                            self.assertEqual(json.loads((old_run / "stage_paths.json").read_text()), {"core": "core-3"})
                            self.assertTrue(old_source.is_dir())
                    finally:
                        os.chdir(previous)

    def test_python_test_failures_and_interruptions_are_visible_in_archive(self):
        for name in NOTEBOOKS:
            for failure in ("exit", "interrupt"):
                with self.subTest(notebook=name, failure=failure), self.workflow(name) as (state, fake, _, cells):
                    self.execute(select_cell(cells, "def run_stage"), state)
                    build = select_cell(cells, 'run_stage("build", "build")')
                    self.execute(build, state)
                    old = state["stage_directory"]("build")
                    old_record = (old / "python_tests.json").read_bytes()
                    self.assertEqual(json.loads(old_record)["status"], "passed")
                    if failure == "exit":
                        fake.fail_next = "python-tests"
                        expected = subprocess.CalledProcessError
                    else:
                        fake.interrupt_python_tests = True
                        expected = KeyboardInterrupt
                    with self.assertRaises(expected):
                        self.execute(build, state)
                    latest = state["stage_directory"]("build")
                    self.assertEqual(latest, state["RUN_ROOT"] / "build-2")
                    record = json.loads((latest / "python_tests.json").read_text())
                    self.assertEqual(record["status"], "failed")
                    self.assertTrue(record["error"])
                    self.assertEqual((old / "python_tests.json").read_bytes(), old_record)
                    output = io.StringIO()
                    with contextlib.redirect_stdout(output):
                        self.execute(select_cell(cells, "from IPython.display import FileLink, display"), state)
                    self.assertIn("Python tests: failed", output.getvalue())
                    with zipfile.ZipFile(state["archive_file"]) as archive:
                        self.assertEqual(json.loads(archive.read("build/python_tests.json"))["status"], "passed")
                        self.assertEqual(json.loads(archive.read("build-2/python_tests.json"))["status"], "failed")

    def test_failed_build_and_damaged_records_do_not_archive_stale_binary(self):
        for name in NOTEBOOKS:
            with self.subTest(notebook=name), self.workflow(name) as (state, fake, _, cells):
                self.execute(select_cell(cells, "def run_stage"), state)
                build = select_cell(cells, 'run_stage("build", "build")')
                archive_cell = select_cell(cells, "from IPython.display import FileLink, display")
                self.execute(build, state)
                self.execute(archive_cell, state)
                first = state["archive_file"]
                first_bytes = first.read_bytes()
                with zipfile.ZipFile(first) as archive:
                    self.assertEqual(archive.read("reproduction/matmul_bench"), state["BINARY"].read_bytes())
                (state["reproduction"] / "matmul_bench").write_bytes(b"stale legacy reproduction binary")
                state["BINARY"].write_bytes(b"changed without a matching build record")
                mismatch_output = io.StringIO()
                with contextlib.redirect_stdout(mismatch_output):
                    self.execute(archive_cell, state)
                self.assertIn("Binary matches latest completed build: False", mismatch_output.getvalue())
                with zipfile.ZipFile(state["archive_file"]) as archive:
                    self.assertNotIn("reproduction/matmul_bench", archive.namelist())
                fake.fail_next = "build"
                with self.assertRaises(subprocess.CalledProcessError):
                    self.execute(build, state)
                failed = state["stage_directory"]("build")
                # A stopped child can leave malformed records; download must retain them.
                (failed / "build_summary.json").write_text('{"status":', encoding="utf-8")
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    self.execute(archive_cell, state)
                self.assertIn("Binary matches latest completed build: False", output.getvalue())
                self.assertIn("Stage status: failed", output.getvalue())
                self.assertIn("unreadable record; see archived file", output.getvalue())
                self.assertIn("Python tests: no record for this attempt", output.getvalue())
                self.assertEqual(first.read_bytes(), first_bytes)
                with zipfile.ZipFile(state["archive_file"]) as archive:
                    self.assertNotIn("reproduction/matmul_bench", archive.namelist())
                    self.assertEqual(archive.read("build-2/build_summary.json"), b'{"status":')


if __name__ == "__main__":
    unittest.main()
