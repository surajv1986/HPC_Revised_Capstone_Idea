#!/usr/bin/env python3
"""Opt-in, single-GPU CUDA tile study; the frozen core configuration is unchanged."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import random
import subprocess
import sys

import numpy as np

from common import (check_output, environment_metadata, find_binary, new_output_dir,
                    prepare_reference, read_trials, utc_now, write_json, write_trials)
from package_source import ROOT, create_package


def integers(value: str) -> list[int]:
    try:
        values = [int(part) for part in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected comma-separated positive integers") from exc
    if not values or len(set(values)) != len(values) or any(n < 1 for n in values):
        raise argparse.ArgumentTypeError("Expected distinct positive integers")
    return values


def run_logged(command: list[str], output: Path, timeout: int) -> subprocess.CompletedProcess:
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "benchmark.command.json", command)
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired as exc:
        for name, data in (("stdout", exc.stdout), ("stderr", exc.stderr)):
            text = data.decode(errors="replace") if isinstance(data, bytes) else (data or "")
            (output / f"benchmark.{name}.txt").write_text(text, encoding="utf-8")
        write_json(output / "execution.json", {"status": "timeout", "timeout_seconds": timeout})
        raise RuntimeError(f"Tile execution timed out: {output}") from exc
    (output / "benchmark.stdout.txt").write_text(result.stdout, encoding="utf-8")
    (output / "benchmark.stderr.txt").write_text(result.stderr, encoding="utf-8")
    write_json(output / "execution.json", {"returncode": result.returncode})
    return result


def accept_configuration(directory: Path, reference: dict, n: int, tile: int,
                         repeats: int, seed: int, expected_device: str | None) -> tuple[list[dict], str]:
    metadata = json.loads((directory / "metadata.json").read_text())
    validation = json.loads((directory / "validation.json").read_text())
    rows = read_trials(directory / "timings.csv")
    if (metadata.get("mode") != "benchmark" or metadata.get("variant") != "cuda-tiled" or
            metadata.get("tile") != tile or metadata.get("n") != n or
            metadata.get("devices_active") != 1 or not metadata.get("device_id") or
            (expected_device is not None and metadata["device_id"] != expected_device)):
        raise ValueError("Tile workload or single-device identity changed")
    if (validation.get("passed") is not True or validation.get("resident_validation_passed") is not True or
            validation.get("operation_validation_passed") is not True or
            validation.get("resident_checked_outputs") != repeats + 1 or
            validation.get("operation_checked_outputs") != repeats + 1):
        raise ValueError("Both GPU timing scopes must validate on every warm-up and trial")
    if len(rows) != repeats or sorted(int(r["trial"]) for r in rows) != list(range(1, repeats + 1)):
        raise ValueError("Tile repeat count or trial sequence differs")
    for row in rows:
        if (row["variant"] != "cuda-tiled" or int(row["n"]) != n or int(row["tile"]) != tile or
                int(row["seed"]) != seed or row["input_hash"] != reference["input_hash"] or
                row["device_set_id"] != metadata["device_id"] or
                float(row["atol"]) != .001 or float(row["rtol"]) != .001):
            raise ValueError("Mismatched tile trial identity or tolerance")
    check_output(directory, n, reference, .001, .001)
    return rows, metadata["device_id"]


def summarize(rows: list[dict]) -> list[dict]:
    records = []
    for n, tile in sorted({(int(row["n"]), int(row["tile"])) for row in rows}):
        selected = [row for row in rows if int(row["n"]) == n and int(row["tile"]) == tile]
        for field, scope in (("kernel_ms", "gpu_kernel"), ("resident_makespan_ms", "gpu_resident_makespan"),
                             ("operation_ms", "gpu_transfer_inclusive")):
            q1, median, q3 = (float(x) for x in np.quantile([float(row[field]) for row in selected], [.25, .5, .75]))
            records.append({"variant": "cuda-tiled", "n": n, "tile": tile, "timing_scope": scope,
                            "trials": len(selected), "median_ms": median, "q1_ms": q1, "q3_ms": q3,
                            "iqr_ms": q3 - q1, "gflops": 2 * n**3 / (median * 1e6),
                            "speedup_vs_tile16": None})
    baselines = {(r["n"], r["timing_scope"]): r["median_ms"] for r in records if r["tile"] == 16}
    for record in records:
        baseline = baselines.get((record["n"], record["timing_scope"]))
        if baseline is not None:
            record["speedup_vs_tile16"] = baseline / record["median_ms"]
    return records


def execute(args: argparse.Namespace) -> Path:
    if any(tile not in (8, 16, 32) for tile in args.tiles) or 16 not in args.tiles:
        raise ValueError("Tiles must include 16 and select only 8,16,32")
    if any(n > 4096 for n in args.sizes) or not 1 <= args.repeats <= 100 or args.timeout < 1:
        raise ValueError("Study requires N<=4096, 1<=repeats<=100 and positive timeout")
    if not 0 <= args.seed <= 4294967295:
        raise ValueError("Seed must fit uint32")
    binary = find_binary(args.binary)
    output = new_output_dir(args.output_dir, "tile-sweep")
    metadata = environment_metadata(binary)
    metadata.update(schema_version=1, study="optional single-GPU tile sensitivity", status="running",
                    started_utc=utc_now(), frozen_core_changed=False,
                    timing_note="Each trial runs resident and transfer-inclusive executions separately; both validate outside timers.",
                    interpretation="One laptop/session and a small size grid; not a universal optimal tile or measured occupancy study.",
                    measurement_order=[], supported_tiles=[], unsupported_tiles=[], completed_configurations=0)
    config = {"sizes": args.sizes, "tiles": args.tiles, "seed": args.seed, "input": "random",
              "warmup": 1, "repeats": args.repeats, "atol": .001, "rtol": .001,
              "order_seed": args.seed, "preflight_n": 33}
    write_json(output / "config.json", config)
    write_json(output / "metadata.json", metadata)
    rows, accepted_device = [], None
    def command(n: int, tile: int, directory: Path, reference: dict, repeats: int) -> list[str]:
        return [str(binary), "--variant", "cuda-tiled", "--tile", str(tile), "--n", str(n),
                "--seed", str(args.seed), "--warmup", "1", "--repeats", str(repeats),
                "--reference", str(reference["path"]), "--output-dir", str(directory)]
    try:
        (output / "reproduction").mkdir()
        create_package(ROOT, output / "reproduction" / "source.zip")
        reference = prepare_reference(binary, output / "references" / "preflight-n33", 33, args.seed, "random")
        for tile in args.tiles:
            directory = output / "preflight" / f"tile{tile}"
            result = run_logged(command(33, tile, directory, reference, 1), directory, args.timeout)
            if result.returncode:
                if result.returncode == 2 and "Unsupported CUDA tile " in result.stderr:
                    metadata["unsupported_tiles"].append({"tile": tile, "reason": result.stderr.strip()})
                    print(f"Unsupported tile {tile}: {result.stderr.strip()}", flush=True)
                    continue
                raise RuntimeError(f"Tile {tile} preflight failed: {result.stderr.strip()}")
            _, accepted_device = accept_configuration(directory, reference, 33, tile, 1, args.seed, accepted_device)
            metadata["supported_tiles"].append(tile)
        if 16 not in metadata["supported_tiles"]:
            raise RuntimeError("The tile16 baseline is unsupported; no comparison is possible")
        metadata["device_id"] = accepted_device
        rng = random.Random(args.seed)
        for n in args.sizes:
            print(f"Preparing N={n} independent NumPy FP64 reference", flush=True)
            reference = prepare_reference(binary, output / "references" / f"n{n}", n, args.seed, "random")
            order = list(metadata["supported_tiles"])
            rng.shuffle(order)
            for tile in order:
                print(f"Measuring cuda-tiled N={n}, tile={tile}, repeats={args.repeats}", flush=True)
                directory = output / "runs" / f"n{n}-tile{tile}"
                metadata["measurement_order"].append({"n": n, "tile": tile})
                write_json(output / "metadata.json", metadata)
                result = run_logged(command(n, tile, directory, reference, args.repeats), directory, args.timeout)
                if result.returncode:
                    raise RuntimeError(f"Tile execution failed: {result.stderr.strip()}")
                trials, _ = accept_configuration(directory, reference, n, tile, args.repeats, args.seed, accepted_device)
                rows.extend(trials)
                write_trials(output / "benchmark.csv", rows)
                metadata["completed_configurations"] += 1
        summary = summarize(rows)
        with (output / "summary.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
            writer.writeheader(); writer.writerows(summary)
        metadata.update(status="complete" if not metadata["unsupported_tiles"] else "partial",
                        finished_utc=utc_now(), trial_count=len(rows))
    except Exception as exc:
        metadata.update(status="failed", finished_utc=utc_now(), error=str(exc), trial_count=len(rows))
        raise
    finally:
        write_json(output / "metadata.json", metadata)
    print(f"Tile study {metadata['status']}: {output}", flush=True)
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True)
    parser.add_argument("--output-dir", help="New directory; existing paths are rejected")
    parser.add_argument("--sizes", type=integers, default=[256, 512, 1024])
    parser.add_argument("--tiles", type=integers, default=[8, 16, 32])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--timeout", type=int, default=180, help="Per benchmark process, seconds")
    try:
        execute(parser.parse_args())
        return 0
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Tile study failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
