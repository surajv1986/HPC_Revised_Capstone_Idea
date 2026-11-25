"""Reproduce the single-thread i7-12700H P-core Cachegrind model (Linux/WSL)."""
import argparse
import csv
from pathlib import Path
import subprocess
import tempfile


def run(output_dir):
    root = Path(__file__).resolve().parents[1]
    output_dir.mkdir(parents=True, exist_ok=False)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp) / "cache-model"
        subprocess.run(["g++", "-std=c++17", "-O3", "-march=x86-64", "-ffp-contract=off",
                        "-fopenmp", "-Iinclude", "src/cache_model_driver.cpp", "src/cpu_locality.cpp",
                        "src/matmul.cpp", "-o", binary], cwd=root, check=True)
        for variant, tile in [("ijk", 1), ("ikj", 1), *(("blocked", b) for b in (16, 32, 64, 128))]:
            raw = output_dir / f"{variant}-{tile}.cg"
            command = ["valgrind", "--tool=cachegrind", "--cache-sim=yes", "--instr-at-start=no",
                       "--I1=32768,8,64", "--D1=49152,12,64", "--LL=25165824,12,64",
                       f"--cachegrind-out-file={raw}", binary, variant, str(tile)]
            result = subprocess.run(command, text=True, capture_output=True)
            raw.with_suffix(".log").write_text(result.stderr)
            result.check_returncode()
            lines = raw.read_text().splitlines()
            events = next(s for s in lines if s.startswith("events:")).split()[1:]
            counts = next(s for s in lines if s.startswith("summary:")).split()[1:]
            assert len(events) == len(counts)
            row = dict(zip(events, map(int, counts)))
            rows.append(dict(n=256, variant=variant, tile=tile if variant=="blocked" else "",
                             input_hash=result.stdout.strip(), **row))
    with (output_dir / "cache-model.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    run(parser.parse_args().output_dir.resolve())
