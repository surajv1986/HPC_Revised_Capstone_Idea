"""Host-independent tests for GPU preflight safeguards and evidence classification."""
from __future__ import annotations

import json
import io
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from kaggle_run import (classify_result, cuda_major, first_visible_gpu, gpu_rows,
                        parse_compute_capability, run_logged, validate_architecture, visible_gpus,
                        run_campaign, verify_multi_gpu)
from package_source import create_package
from profile_project import (application, resolve_report_artifact, sanitizer_failure_is_fatal,
                             selected_tools, verify_capture, exported_gpu_evidence, accept_export, selected_variants)


class KaggleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp_root = Path(__file__).resolve().parents[1] / "build" / "test-kaggle-temp"
        cls.temp_root.mkdir(parents=True, exist_ok=True)

    def test_architecture_is_detected_not_fixed(self):
        self.assertEqual(parse_compute_capability("7.5"), "75")
        self.assertEqual(parse_compute_capability("8.6"), "86")
        self.assertEqual(parse_compute_capability("10.0"), "100")
        self.assertEqual(cuda_major("Cuda compilation tools, release 12.8, V12.8.93"), 12)

    def test_cuda13_rejects_p100_but_cuda12_accepts_it(self):
        with self.assertRaisesRegex(ValueError, "P100"):
            validate_architecture("60", 13)
        validate_architecture("60", 12, {"60", "75"})
        validate_architecture("75", 13, {"75", "86"})
        with self.assertRaises(ValueError):
            validate_architecture("86", 12, {"60", "75"})

    def test_gpu_visibility_selects_actual_device(self):
        rows = gpu_rows("0, GPU-aaa, Device A, 7.5, 15360, 555.1\n1, GPU-bbb, Device B, 8.6, 4096, 555.1\n")
        self.assertEqual(first_visible_gpu(rows, "1")["name"], "Device B")
        self.assertEqual(first_visible_gpu(rows, "GPU-bbb")["index"], "1")
        self.assertIsNone(first_visible_gpu(rows, "-1"))
        self.assertIsNone(first_visible_gpu(rows, ""))
        self.assertEqual([r["index"] for r in visible_gpus(rows, "1,0")], ["1", "0"])
        self.assertEqual(len(visible_gpus(rows, "0,0")), 1)

    def test_profile_variant_selection_rejects_conflicts(self):
        self.assertEqual(selected_variants(multi_gpu=True), ["cuda-basic", "cuda-tiled", "cuda-multi"])
        self.assertEqual(selected_variants("cuda-multi"), ["cuda-multi"])
        for value, multi, cpu in (("cuda-multi", True, False), (None, True, True),
                                  ("cuda-basic", False, True), ("cuda-multi,cuda-multi", False, False),
                                  ("serial", False, False)):
            with self.assertRaises(ValueError):
                selected_variants(value, multi, cpu)

    def test_permission_errors_never_become_success(self):
        self.assertEqual(classify_result(1, "ERR_NVGPUCTRPERM", ""), "permission_denied")
        self.assertEqual(classify_result(255, "", "Operation not permitted"), "permission_denied")
        self.assertEqual(classify_result(99, "", "invalid global write"), "failed")
        self.assertEqual(classify_result(0, "ok", ""), "completed")

    def test_sanitizer_environment_failure_is_incomplete_not_a_kernel_defect(self):
        stderr = ("Failed to initialize WDDM debugger interface. Please run EnableDebuggerInterface.bat "
                  "as an administrator. Device not supported. Please refer to Supported Devices")
        status = classify_result(99, "", stderr)
        self.assertEqual(status, "unsupported_environment")
        self.assertFalse(sanitizer_failure_is_fatal({"tool": "sanitizer", "status": status, "exit_code": 99}))
        self.assertTrue(sanitizer_failure_is_fatal({"tool": "sanitizer", "status": "failed", "exit_code": 99}))

    def test_report_artifact_accepts_both_ncu_extensions(self):
        with tempfile.TemporaryDirectory(dir=self.temp_root) as directory:
            prefix = Path(directory) / "capture"
            alternative = prefix.with_suffix(".nsight-cuprof")
            alternative.write_bytes(b"test report")
            self.assertEqual(resolve_report_artifact(prefix, "ncu"), alternative)
            preferred = prefix.with_suffix(".ncu-rep")
            preferred.write_bytes(b"test report")
            self.assertEqual(resolve_report_artifact(prefix, "ncu"), preferred)

    def test_nsys_requires_actual_kernel_and_copy_events(self):
        exported = ('Time (%),Total Time (ns),Instances,Name\n'
                    '100,4000,1,basic_matmul(float*)\n\n'
                    'Time (%),Total Time (ns),Count,Operation\n'
                    '70,1000,2,[CUDA memcpy Host-to-Device]\n'
                    '30,500,1,[CUDA memcpy Device-to-Host]\n')
        evidence = exported_gpu_evidence("nsys", "cuda-basic", exported)
        self.assertEqual(evidence["h2d_copy_events"], 2)
        with self.assertRaises(ValueError):
            exported_gpu_evidence("nsys", "cuda-basic", exported.replace('30,500,1,[CUDA memcpy Device-to-Host]', ''))
        with self.assertRaises(ValueError):
            exported_gpu_evidence("nsys", "cuda-tiled", exported)

    def test_ncu_requires_numeric_metrics_for_selected_kernel(self):
        exported = ('Kernel Name,Metric Name,Metric Value\n'
                    'tiled_matmul(float*),dram__bytes_read.sum,4096\n')
        self.assertEqual(exported_gpu_evidence("ncu", "cuda-tiled", exported)["selected_kernel_metric_rows"], 1)
        with self.assertRaises(ValueError):
            exported_gpu_evidence("ncu", "cuda-tiled", exported.replace('4096', 'nan'))

    def test_multi_nsys_requires_actual_two_device_trace_events(self):
        exported = ('Time (%),Total Time (ns),Instances,Name\n'
                    '100,4000,2,tiled_matmul_rect(float*)\n\n'
                    'Time (%),Total Time (ns),Count,Operation\n'
                    '70,1000,4,[CUDA memcpy Host-to-Device]\n'
                    '30,500,2,[CUDA memcpy Device-to-Host]\n')
        with self.assertRaises(ValueError):
            exported_gpu_evidence("nsys", "cuda-multi", exported)
        trace = '\nStart (ns),Duration (ns),Device ID,Name\n'
        for device in (0, 1):
            for name in ('tiled_matmul_rect(float*)', '[CUDA memcpy Host-to-Device]',
                         '[CUDA memcpy Host-to-Device]', '[CUDA memcpy Device-to-Host]'):
                trace += f'0,100,{device},{name}\n'
        evidence = exported_gpu_evidence("nsys", "cuda-multi", exported + trace, [0, 1])
        self.assertEqual(evidence["per_device_events"]["1"]["kernels"], 1)
        with self.assertRaises(ValueError):
            exported_gpu_evidence("nsys", "cuda-multi", exported + trace.replace(',1,', ',0,'), [0, 1])

    def test_multi_ncu_rejects_one_device_or_multiple_application_launches(self):
        header = 'ID,Device,Kernel Name,Metric Name,Metric Unit,Metric Value\n'
        a = '0,0,tiled_matmul_rect(float*),dram__bytes_read.sum,byte,4096\n'
        b = '1,1,tiled_matmul_rect(float*),dram__bytes_read.sum,byte,4096\n'
        evidence = exported_gpu_evidence("ncu", "cuda-multi", header + a + b, [0, 1])
        self.assertEqual(evidence["per_device_launch_ids"], {"0": ["0"], "1": ["1"]})
        for text in (header + a, header + a + b + a.replace('0,0,', '2,0,')):
            with self.assertRaises(ValueError):
                exported_gpu_evidence("ncu", "cuda-multi", text, [0, 1])
        with self.assertRaises(ValueError):
            exported_gpu_evidence("ncu", "cuda-tiled", header + a)

    def test_failed_export_is_capture_only(self):
        with tempfile.TemporaryDirectory(dir=self.temp_root) as directory:
            record = {"status": "completed", "tool": "nsys", "variant": "cuda-basic",
                      "report_export": {"status": "failed"}}
            accept_export(record, Path(directory))
            self.assertEqual(record["collection_status"], "completed")
            self.assertEqual(record["status"], "capture_only")

    def test_exact_argv_and_exit_status_are_preserved(self):
        with tempfile.TemporaryDirectory(dir=self.temp_root) as directory:
            target = Path(directory)
            command = [sys.executable, "-c", "import sys; print('real stdout'); print('real stderr', file=sys.stderr); sys.exit(7)"]
            record = run_logged(command, target, "run")
            self.assertEqual(record["exit_code"], 7)
            self.assertEqual(record["argv"], command)
            self.assertEqual(record["status"], "failed")
            self.assertIn("real stdout", (target / record["stdout"]).read_text())
            self.assertIn("real stderr", (target / record["stderr"]).read_text())

    def test_live_progress_arrives_before_exit_and_preserves_logs(self):
        with tempfile.TemporaryDirectory(dir=self.temp_root) as directory:
            target = Path(directory)
            output = io.StringIO()
            record = []
            command = [sys.executable, '-u', '-c', "import time,sys; print('trial-start',flush=True); time.sleep(.5); print('trial-end',file=sys.stderr,flush=True)"]
            with patch('sys.stdout', output), patch('sys.stderr', output):
                worker = threading.Thread(target=lambda: record.append(run_logged(command, target, 'live', live=True, heartbeat_seconds=.1)))
                worker.start()
                deadline = time.monotonic() + 3
                while 'trial-start' not in output.getvalue() and time.monotonic() < deadline:
                    time.sleep(.01)
                self.assertIn('trial-start', output.getvalue())
                self.assertTrue(worker.is_alive(), 'Progress was buffered until child completion')
                worker.join(5)
            self.assertFalse(worker.is_alive())
            self.assertEqual(record[0]['status'], 'completed')
            self.assertIn('still running', output.getvalue())
            self.assertEqual((target / 'live.stdout.txt').read_text(), 'trial-start\n')
            self.assertEqual((target / 'live.stderr.txt').read_text(), 'trial-end\n')

    def test_live_timeout_retains_partial_output(self):
        with tempfile.TemporaryDirectory(dir=self.temp_root) as directory:
            target = Path(directory)
            with patch('sys.stdout', io.StringIO()):
                record = run_logged([sys.executable, '-u', '-c', "import time; print('started',flush=True); time.sleep(20)"],
                                    target, 'timeout', timeout=.5, live=True)
            self.assertEqual(record['status'], 'timed_out')
            self.assertIn('started', (target / record['stdout']).read_text())

    def test_campaign_streams_progress_and_forwards_multi_gpu(self):
        with tempfile.TemporaryDirectory(dir=self.temp_root) as directory:
            with patch('kaggle_run.run_logged', return_value={'status': 'completed'}) as runner:
                run_campaign(Path('source'), Path('binary'), Path(directory), 'pilot', False, 4, True)
            call = runner.call_args_list[0]
            self.assertTrue(call.kwargs['live'])
            self.assertIn('--include-multi-gpu', call.args[0])

    def test_runtime_device_preflight_rejects_single_active_device(self):
        with tempfile.TemporaryDirectory(dir=self.temp_root) as directory:
            root = Path(directory)
            (root / 'application').mkdir()
            (root / 'application/validation.json').write_text('{"passed":true}')
            (root / 'application/metadata.json').write_text('{"devices_active":1,"active_device_ordinals":[0]}')
            with patch('kaggle_run.run_logged', return_value={'status': 'completed'}):
                with self.assertRaisesRegex(ValueError, 'Two-device'):
                    verify_multi_gpu(Path('binary'), root)

    def test_dual_capture_needs_two_application_launches_and_device_map(self):
        with tempfile.TemporaryDirectory(dir=self.temp_root) as directory:
            root = Path(directory)
            metadata = {'mode': 'profile', 'variant': 'cuda-multi', 'input_hash': 'hash',
                        'devices_active': 2, 'active_device_ordinals': [0, 1],
                        'profiling': {'scope': 'operation', 'captured_launches': 2, 'captured_operations': 1,
                                      'per_device_launches': {'0': 1, '1': 1}, 'benchmark_rows_written': False}}
            (root / 'metadata.json').write_text(json.dumps(metadata))
            (root / 'validation.json').write_text('{"passed":true}')
            (root / 'timings.csv').write_text('trial,kernel_ms\n')
            verify_capture(root, 'operation', 'cuda-multi')
            metadata['profiling']['per_device_launches'] = {'0': 2}
            (root / 'metadata.json').write_text(json.dumps(metadata))
            with self.assertRaisesRegex(ValueError, 'Dual-device'):
                verify_capture(root, 'operation', 'cuda-multi')

    def test_profile_argv_scopes_and_one_launch(self):
        command = application(Path("binary"), Path("output"), "cuda-tiled", 1024, 42, "operation")
        self.assertIn("--profile-only", command)
        self.assertEqual(command[command.index("--profile-scope") + 1], "operation")
        self.assertEqual(command[command.index("--repeats") + 1], "1")
        self.assertEqual(selected_tools("ncu,sanitizer"), ["ncu", "sanitizer"])
        with self.assertRaises(ValueError):
            selected_tools("ncu,unknown")

    def test_profile_capture_rejects_benchmark_rows(self):
        with tempfile.TemporaryDirectory(dir=self.temp_root) as directory:
            target = Path(directory)
            (target / "metadata.json").write_text(json.dumps({"mode": "profile", "profiling": {
                "scope": "kernel", "captured_launches": 1, "benchmark_rows_written": False}}))
            (target / "validation.json").write_text('{"passed":true}')
            (target / "timings.csv").write_text("trial,cpu_ms\n")
            verify_capture(target, "kernel")
            (target / "timings.csv").write_text("trial,cpu_ms\n1,4.2\n")
            with self.assertRaises(ValueError):
                verify_capture(target, "kernel")

    def test_source_package_excludes_build_results_and_credentials(self):
        with tempfile.TemporaryDirectory(dir=self.temp_root) as directory:
            root = Path(directory)
            (root / "CMakeLists.txt").write_text("project(test)")
            for name in ("src", "results", "build", ".git", "scripts"):
                (root / name).mkdir()
            (root / "src" / "main.cpp").write_text("int main(){}")
            (root / "results" / "fake.json").write_text("{}")
            (root / "scripts" / ".env").write_text("PRIVATE=secret")
            (root / "scripts" / "author_deck.mjs").write_text("private design runtime")
            output = root / "artifacts" / "hpc_source.zip"
            record = create_package(root, output)
            self.assertGreater(record["size_bytes"], 0)
            with zipfile.ZipFile(output) as archive:
                names = archive.namelist()
                self.assertIn("src/main.cpp", names)
                self.assertIn("source_manifest.json", names)
                self.assertNotIn("scripts/.env", names)
                self.assertNotIn("results/fake.json", names)
                self.assertNotIn("scripts/author_deck.mjs", names)
            with self.assertRaises(FileExistsError):
                create_package(root, output)


if __name__ == "__main__":
    unittest.main()
