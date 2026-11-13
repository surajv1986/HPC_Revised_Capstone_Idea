#!/usr/bin/env python3
"""Run matched, validated trials. Every invocation creates a new result directory."""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
from pathlib import Path
import sys
import warnings

import numpy as np

from common import (ROOT, capture, check_output, environment_metadata, find_binary,
                    new_output_dir, permitted_cpus, prepare_reference, read_trials,
                    utc_now, write_json, write_trials)


def load_config(path: Path) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.get("schema_version") != 1:
        raise ValueError("Configuration requires schema_version=1")
    for name in ("sizes", "threads"):
        values = config.get(name)
        if not isinstance(values, list) or not values or any(type(x) is not int or x < 1 for x in values):
            raise ValueError(f"{name} must contain positive integers")
        if len(values) != len(set(values)):
            raise ValueError(f"Duplicate entries in {name}")
    for name, minimum in (("warmup", 0), ("repeats", 1), ("seed", 0)):
        value = config.get(name)
        if type(value) is not int or value < minimum:
            raise ValueError(f"Invalid integer {name}")
    if config["seed"] > 4294967295:
        raise ValueError("Seed must fit uint32")
    if config.get("tile") != 16:
        raise ValueError("The frozen experiment profile uses tile=16")
    if config.get("input") not in ("random", "identity", "zero", "ones", "manual"):
        raise ValueError("Unknown input fixture")
    if config["input"] == "manual" and config["sizes"] != [2]:
        raise ValueError("The manual fixture requires sizes=[2]")
    for name in ("atol", "rtol"):
        value = config.get(name)
        if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid nonnegative finite {name}")
    return config


def execute(args: argparse.Namespace) -> Path:
    if args.include_multi_gpu and not args.include_cuda:
        raise ValueError("--include-multi-gpu requires --include-cuda")
    binary = find_binary(args.binary)
    config_path = Path(args.config).resolve()
    config = load_config(config_path)
    limit = permitted_cpus()
    if args.max_threads is not None:
        if args.max_threads < 1:
            raise ValueError("--max-threads must be positive")
        limit = min(limit, args.max_threads)
    threads = [p for p in config["threads"] if p <= limit]
    if not threads:
        raise ValueError("No configured OpenMP thread count fits the process CPU allowance")
    output = new_output_dir(args.output_dir, "run")
    write_json(output / "config.json", config)
    metadata = environment_metadata(binary)
    metadata.update({"schema_version": 1, "started_utc": utc_now(), "status": "running",
                     "binary": str(binary), "source_config": str(config_path),
                     "cuda_requested": args.include_cuda,
                     "multi_gpu_requested": args.include_multi_gpu,
                     "excluded_variants": ([] if args.include_cuda else ["cuda-basic", "cuda-tiled"])
                     + ([] if args.include_multi_gpu else ["cuda-multi"]),
                     "requested_threads": config["threads"], "allowed_threads": threads,
                     "dropped_threads": [p for p in config["threads"] if p not in threads],
                     "thread_cap": limit, "completed_configurations": 0,
                     "measurement_order": "sizes in configuration order; serial, OpenMP threads, CUDA variants",
                     "reference_scope": "one NumPy FP64 reference per input, outside all timing trials"})
    write_json(output / "metadata.json", metadata)
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer), warnings.catch_warnings(record=True) as config_warnings:
        warnings.simplefilter("always")
        np.show_config()
    for warning in config_warnings:
        buffer.write(f"\nNumPy configuration note: {warning.message}\n")
    (output / "numpy_blas_config.txt").write_text(buffer.getvalue(), encoding="utf-8")
    rows = []
    try:
        capture([str(binary), "--version"], output, "binary-version")
        print(f"Results: {output}", flush=True)
        print(f"OpenMP threads: {threads}; CUDA: {'included' if args.include_cuda else 'excluded'}", flush=True)
        for n in config["sizes"]:
            reference_dir = output / "references" / f"n{n}-seed{config['seed']}-{config['input']}"
            print(f"Preparing N={n} and independent FP64 reference", flush=True)
            reference = prepare_reference(binary, reference_dir, n, config["seed"], config["input"])
            variants = [("serial", 1)] + [("omp", p) for p in threads]
            if args.include_cuda:
                variants.extend((("cuda-basic", 1), ("cuda-tiled", 1)))
            if getattr(args, "include_multi_gpu", False):
                variants.append(("cuda-multi", 1))
            for variant, p in variants:
                run_dir = output / "runs" / f"n{n}-{variant}-p{p}"
                print(f"  {variant}, N={n}, requested threads={p}", flush=True)
                command = [str(binary), "--variant", variant, "--n", str(n), "--threads", str(p),
                           "--tile", str(config["tile"]), "--seed", str(config["seed"]),
                           "--input", config["input"], "--warmup", str(config["warmup"]),
                           "--repeats", str(config["repeats"]), "--atol", str(config["atol"]),
                           "--rtol", str(config["rtol"]), "--output-dir", str(run_dir),
                           "--reference", str(reference["path"])]
                capture(command, run_dir, "benchmark")
                check_output(run_dir, n, reference, config["atol"], config["rtol"],
                             exact=config["input"] in ("manual", "zero", "ones", "identity"))
                trials = read_trials(run_dir / "timings.csv")
                if len(trials) != config["repeats"] or sorted(int(r["trial"]) for r in trials) != list(range(1, config["repeats"] + 1)):
                    raise ValueError(f"Unexpected repeat count or trial sequence: {run_dir}")
                for trial in trials:
                    if (trial["input_hash"] != reference["input_hash"] or int(trial["n"]) != n or
                            int(trial["seed"]) != config["seed"] or trial["variant"] != variant or
                            float(trial["atol"]) != config["atol"] or float(trial["rtol"]) != config["rtol"]):
                        raise ValueError(f"Mismatched identity or tolerance in {run_dir}")
                if variant == "omp" and (any(int(r["threads_requested"]) != p for r in trials) or
                                          len({r["threads_actual"] for r in trials}) != 1):
                    raise ValueError("OpenMP thread metadata differs from the requested or observed configuration")
                rows.extend(trials)
                # Preserve completed validated trials even if a later configuration fails.
                write_trials(output / "benchmark.csv", rows)
                metadata["completed_configurations"] += 1
                write_json(output / "metadata.json", metadata)
            del reference
        metadata.update({"status": "complete", "finished_utc": utc_now(), "trial_count": len(rows)})
        write_json(output / "metadata.json", metadata)
        print(f"Completed {metadata['completed_configurations']} configurations, {len(rows)} measured trials.", flush=True)
        return output
    except Exception as exc:
        metadata.update({"status": "failed", "finished_utc": utc_now(), "error": str(exc),
                         "trial_count": len(rows)})
        write_json(output / "metadata.json", metadata)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs" / "core.json"))
    parser.add_argument("--binary", help="Built matmul_bench executable; auto-detects build/ if omitted")
    parser.add_argument("--output-dir", help="New directory; existing paths are rejected to preserve evidence")
    parser.add_argument("--include-cuda", action="store_true", help="Explicitly run both real CUDA variants")
    parser.add_argument("--include-multi-gpu", action="store_true", help="Include 2-GPU collaborative tiled variant")
    parser.add_argument("--max-threads", type=int, help="Optional cap below the detected process CPU allowance")
    args = parser.parse_args()
    try:
        execute(args)
        return 0
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        print(f"Benchmark failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
