#!/usr/bin/env python3
"""Plot an accepted optional tile study, keeping kernel and offload scopes separate."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import read_trials
from run_tile_sweep import summarize


def plot(source: Path, output: Path) -> None:
    rows = read_trials(source)
    if any(row["variant"] != "cuda-tiled" or int(row["tile"]) not in (8, 16, 32) for row in rows):
        raise ValueError("Expected only cuda-tiled tile 8,16,32 trials")
    for n in {row["n"] for row in rows}:
        selected = [row for row in rows if row["n"] == n]
        if len({(row["seed"], row["input_hash"], row["atol"], row["rtol"], row["device_set_id"]) for row in selected}) != 1:
            raise ValueError("Tile comparison requires matched input, tolerance and device")
    records = summarize(rows)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for ax, scope, title in zip(axes, ("gpu_kernel", "gpu_transfer_inclusive"),
                                ("Resident kernel (CUDA events)", "Transfer-inclusive operation (host)")):
        for tile in sorted({record["tile"] for record in records}):
            selected = [r for r in records if r["tile"] == tile and r["timing_scope"] == scope]
            x = [r["n"] for r in selected]
            ax.plot(x, [r["median_ms"] for r in selected], marker="o", label=f"Tile {tile}")
            ax.fill_between(x, [r["q1_ms"] for r in selected], [r["q3_ms"] for r in selected], alpha=.15)
        ax.set(title=title, xlabel="Square matrix dimension N", ylabel="Milliseconds (median and IQR)", yscale="log")
        ax.set_xticks(sorted({r["n"] for r in records}))
        ax.grid(alpha=.2)
        ax.legend()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plot(args.input, args.output)


if __name__ == "__main__":
    main()
