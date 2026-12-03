#!/usr/bin/env python3
"""Independent full-matrix checks, including exact fixtures and partial CUDA tiles."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

from common import (capture, check_output, environment_metadata, find_binary, new_output_dir,
                    prepare_reference, utc_now, write_json)


def execute(args: argparse.Namespace) -> Path:
    if args.include_multi_gpu and not args.include_cuda:
        raise ValueError("--include-multi-gpu requires --include-cuda")
    binary = find_binary(args.binary)
    output = new_output_dir(args.output_dir, "validation")
    variants = ["serial", "omp"] + (["cuda-basic", "cuda-tiled"] if args.include_cuda else []) + (["cuda-multi"] if getattr(args, "include_multi_gpu", False) else [])
    cases = [("manual", 2), ("identity", 17), ("zero", 17), ("ones", 33)]
    cases.extend(("random", n) for n in (1, 17, 31, 33, 257))
    checks = []
    report = {"schema_version": 1, "started_utc": utc_now(), "status": "running",
              "cuda_requested": args.include_cuda, "multi_gpu_requested": args.include_multi_gpu,
              "environment": environment_metadata(binary), "checks": checks}
    write_json(output / "validation_summary.json", report)
    try:
        for fixture, n in cases:
            reference_dir = output / "references" / f"{fixture}-n{n}"
            reference = prepare_reference(binary, reference_dir, n, args.seed, fixture)
            for variant in variants:
                run_dir = output / "runs" / f"{fixture}-n{n}-{variant}"
                print(f"Checking {fixture} N={n} {variant}", flush=True)
                threads = args.threads if variant == "omp" else 1
                command = [str(binary), "--variant", variant, "--n", str(n), "--threads", str(threads),
                           "--tile", "16", "--seed", str(args.seed), "--input", fixture,
                           "--warmup", "0", "--repeats", "1", "--atol", "0.001", "--rtol", "0.001",
                           "--reference", str(reference["path"]), "--output-dir", str(run_dir)]
                capture(command, run_dir, "validation")
                result = check_output(run_dir, n, reference, 0.001, 0.001, exact=fixture != "random")
                checks.append({"fixture": fixture, "n": n, "variant": variant, **result})
                write_json(output / "validation_summary.json", report)
        report.update({"status": "complete", "finished_utc": utc_now(), "check_count": len(checks)})
        write_json(output / "validation_summary.json", report)
        print(f"All {len(checks)} independent checks passed. Results: {output}", flush=True)
        return output
    except Exception as exc:
        report.update({"status": "failed", "finished_utc": utc_now(), "error": str(exc)})
        write_json(output / "validation_summary.json", report)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary")
    parser.add_argument("--output-dir")
    parser.add_argument("--include-cuda", action="store_true")
    parser.add_argument("--include-multi-gpu", action="store_true")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        if args.threads < 1 or not 0 <= args.seed <= 4294967295:
            raise ValueError("Threads must be positive and seed must fit uint32")
        execute(args)
        return 0
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Validation failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
