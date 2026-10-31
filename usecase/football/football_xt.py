#!/usr/bin/env python3
"""Expected Threat (xT) for football on the project's four matrix-multiplication kernels.

The pitch is cut into an nx x ny grid of zones, so the zone count is the matrix size N:
16x16 = 256, 32x16 = 512, 32x32 = 1,024 and 64x32 = 2,048 (the abstract's N range, with no padding).
From StatsBomb open event data:

  M[z, z']  probability that the ball is moved (completed pass or carry) from zone z to z'
  r[z]      probability that an action in z is a shot, times the mean StatsBomb xG of shots from z

Expected Threat is the chance that possession in z ends in a goal within the next K actions:

  xT = (I + M + M^2 + ... + M^(K-1)) r

The matrix series is built by doubling, which is all dense FP32 matrix products:

  S <- S + P S,  P <- P P        (S starts at I and P at M; after j steps K = 2^j)

Every product runs through matmul_bench with --input file and is validated against an FP64
reference of its own inputs. Each variant feeds its own FP32 results into the next product, so
the final xT also shows how rounding accumulates over the chain against a pure FP64 chain.
xT added per player (sum of xT[end] - xT[start] over their completed passes and carries) turns
the result into a readable ranking.

Data: StatsBomb Open Data (github.com/statsbomb/open-data), downloaded at run time and never
committed; credit StatsBomb as the data source as their user agreement requires.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
from pathlib import Path
import sys
import urllib.request

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from kernels import add_speedups, find_binary, multiply, resolve_variants  # noqa: E402

BASE_URL = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
PITCH_X, PITCH_Y = 120.0, 80.0          # StatsBomb coordinates; the team in possession attacks towards x = 120
GRIDS = {256: (16, 16), 512: (32, 16), 1024: (32, 32), 2048: (64, 32)}
FAILED_TYPES = {"Dispossessed", "Miscontrol"}


# ---------------------------------------------------------------- data
def fetch_json(url: str, path: Path):
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=120) as response:
            payload = response.read()
        tmp = path.with_suffix(".part")
        tmp.write_bytes(payload)
        tmp.replace(path)
    return json.loads(path.read_text(encoding="utf-8"))


def load_events(data_dir: Path, competition: str, season: str, max_matches: int | None) -> tuple[list[dict], dict]:
    competitions = fetch_json(f"{BASE_URL}/competitions.json", data_dir / "competitions.json")
    chosen = [c for c in competitions if c["competition_name"] == competition and c["season_name"] == season]
    if not chosen:
        raise ValueError(f"{competition} {season} is not in StatsBomb open data")
    cid, sid = chosen[0]["competition_id"], chosen[0]["season_id"]
    matches = fetch_json(f"{BASE_URL}/matches/{cid}/{sid}.json", data_dir / "matches" / f"{cid}-{sid}.json")
    matches = sorted(matches, key=lambda m: m["match_id"])[:max_matches]
    events = []
    for i, match in enumerate(matches, 1):
        print(f"\r  events {i}/{len(matches)}", end="", flush=True)
        events.extend(fetch_json(f"{BASE_URL}/events/{match['match_id']}.json",
                                 data_dir / "events" / f"{match['match_id']}.json"))
    print()
    return events, {"competition": competition, "season": season, "matches": len(matches)}


def actions(events: list[dict]) -> dict[str, list]:
    """Completed moves (start, end, player, team), failed actions (start) and non-penalty shots (start, xG)."""
    moves, failed, shots = [], [], []
    for event in events:
        kind = event["type"]["name"]
        start = event.get("location")
        if start is None:
            continue
        if kind == "Pass":
            if event["pass"].get("outcome") is None:
                moves.append((start, event["pass"]["end_location"], event.get("player", {}).get("name", "?"),
                              event.get("team", {}).get("name", "?")))
            else:
                failed.append(start)
        elif kind == "Carry":
            moves.append((start, event["carry"]["end_location"], event.get("player", {}).get("name", "?"),
                          event.get("team", {}).get("name", "?")))
        elif kind in FAILED_TYPES:
            failed.append(start)
        elif kind == "Shot" and event["shot"]["type"]["name"] != "Penalty":
            shots.append((start, float(event["shot"]["statsbomb_xg"])))
    return {"moves": moves, "failed": failed, "shots": shots}


def zone_of(points: np.ndarray, nx: int, ny: int) -> np.ndarray:
    """Zone index ix * ny + iy for an (k, 2) array of StatsBomb (x, y) locations."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    ix = np.clip((points[:, 0] / PITCH_X * nx).astype(int), 0, nx - 1)
    iy = np.clip((points[:, 1] / PITCH_Y * ny).astype(int), 0, ny - 1)
    return ix * ny + iy


def transition_model(acts: dict, nx: int, ny: int) -> tuple[np.ndarray, np.ndarray, dict]:
    """Move matrix M (rows sum to the move probability) and reward r = shot probability x mean xG."""
    n = nx * ny
    starts = zone_of([m[0] for m in acts["moves"]], nx, ny)
    ends = zone_of([m[1] for m in acts["moves"]], nx, ny)
    move_counts = np.zeros((n, n))
    np.add.at(move_counts, (starts, ends), 1.0)
    shot_zones = zone_of([s[0] for s in acts["shots"]], nx, ny) if acts["shots"] else np.zeros(0, dtype=int)
    shots = np.bincount(shot_zones, minlength=n).astype(float)
    xg = np.bincount(shot_zones, weights=[s[1] for s in acts["shots"]], minlength=n)
    failed = np.bincount(zone_of(acts["failed"], nx, ny), minlength=n).astype(float) if acts["failed"] else np.zeros(n)
    total = move_counts.sum(axis=1) + shots + failed
    m = np.divide(move_counts, total[:, None], out=np.zeros_like(move_counts), where=total[:, None] > 0)
    shot_probability = np.divide(shots, total, out=np.zeros(n), where=total > 0)
    mean_xg = np.divide(xg, shots, out=np.zeros(n), where=shots > 0)
    stats = {"zones": n, "zones_with_actions": int((total > 0).sum()), "moves": len(acts["moves"]),
             "shots": len(acts["shots"]), "failed": len(acts["failed"]),
             "nonzero_transitions": int((move_counts > 0).sum()), "transition_density": float((move_counts > 0).mean())}
    return m, shot_probability * mean_xg, stats


def xt_series(m: np.ndarray, steps: int, matmul) -> np.ndarray:
    """S = I + M + ... + M^(2^steps - 1) by doubling; matmul(a, b, tag) performs each product."""
    s = np.eye(m.shape[0], dtype=m.dtype)
    p = m.copy()
    for step in range(1, steps + 1):
        s = s + matmul(p, s, f"PS{step}")
        if step < steps:
            p = matmul(p, p, f"PP{step}")
    return s


def xt_added(acts: dict, xt: np.ndarray, nx: int, ny: int, top: int) -> list[dict]:
    starts = zone_of([m[0] for m in acts["moves"]], nx, ny)
    ends = zone_of([m[1] for m in acts["moves"]], nx, ny)
    gain = xt[ends] - xt[starts]
    totals: dict[tuple[str, str], float] = {}
    for (_, _, player, team), value in zip(acts["moves"], gain.tolist()):
        totals[(player, team)] = totals.get((player, team), 0.0) + value
    ranked = sorted(totals.items(), key=lambda item: -item[1])[:top]
    return [{"player": player, "team": team, "xt_added": round(value, 3)} for (player, team), value in ranked]


# ---------------------------------------------------------------- pipeline
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--binary", help="matmul_bench executable (default: first found in the project's build folders)")
    parser.add_argument("--competition", default="FIFA World Cup")
    parser.add_argument("--season", default="2022")
    parser.add_argument("--max-matches", type=int, help="Use only the first M matches (quick runs)")
    parser.add_argument("--data-dir", default=str(HERE.parent / "data" / "statsbomb"))
    parser.add_argument("--output-dir", help="Default: usecase/results/football/<UTC timestamp>")
    parser.add_argument("--variants", default="auto", help="Comma list, or auto = serial,omp (+ CUDA if built)")
    parser.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 1), help="OpenMP threads")
    parser.add_argument("--sizes", default="256,512,1024,2048", help="Zone counts: 256, 512, 1024, 2048")
    parser.add_argument("--steps", type=int, default=5, help="Doubling steps; horizon K = 2^steps actions")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--top", type=int, default=10)
    parser.add_argument("--keep-matrices", action="store_true")
    args = parser.parse_args()
    try:
        sizes = sorted({int(v) for v in args.sizes.split(",")})
        if any(n not in GRIDS for n in sizes) or not 1 <= args.steps <= 10:
            raise ValueError(f"--sizes must be from {sorted(GRIDS)} and --steps 1..10")
        binary = find_binary(args.binary)
        output = Path(args.output_dir) if args.output_dir else (
            HERE.parent / "results" / "football" / dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
        output = output.resolve()
        output.mkdir(parents=True, exist_ok=False)
        variants = resolve_variants(args.variants, binary, output)
        print(f"Loading StatsBomb {args.competition} {args.season}", flush=True)
        events, source = load_events(Path(args.data_dir).resolve(), args.competition, args.season, args.max_matches)
        acts = actions(events)
        print(f"{len(acts['moves'])} completed passes/carries, {len(acts['shots'])} shots, "
              f"{len(acts['failed'])} failed actions; variants {', '.join(variants)}; "
              f"horizon {2 ** args.steps} actions", flush=True)

        records, grids, rankings = [], [], {}
        xt_maps = {}
        for n in sizes:
            nx, ny = GRIDS[n]
            m, reward, stats = transition_model(acts, nx, ny)
            exact = xt_series(m, args.steps, lambda a, b, tag: a @ b) @ reward   # pure FP64 chain
            print(f"Grid {nx}x{ny} (N={n}): {stats['zones_with_actions']} zones used, "
                  f"transition density {stats['transition_density']:.2%}", flush=True)
            grid = {"n": n, "grid": f"{nx}x{ny}", **stats, "xt_max_fp64": float(exact.max())}
            for variant in variants:
                products = []

                def kernel(a, b, tag, variant=variant, n=n, products=products):
                    c, record = multiply(binary, variant, a, b, output / f"n{n}" / variant / tag, threads=args.threads,
                                         warmup=args.warmup, repeats=args.repeats, keep=args.keep_matrices,
                                         label=f"{nx}x{ny} {tag}")
                    products.append({**record, "stage": "product", "product": tag, "grid": f"{nx}x{ny}"})
                    return c.astype(np.float32)

                xt = xt_series(m.astype(np.float32), args.steps, kernel).astype(np.float64) @ reward
                records.extend(products)
                top_fp64 = set(np.argsort(-exact, kind="stable")[:args.top].tolist())
                top_variant = set(np.argsort(-xt, kind="stable")[:args.top].tolist())
                chain = {"stage": "chain", "grid": f"{nx}x{ny}", "n": n, "variant": variant,
                         "threads": products[0]["threads"], "products": len(products),
                         "validation_passed": all(p["validation_passed"] for p in products),
                         "max_abs_error": max(p["max_abs_error"] for p in products),
                         "compute_ms": sum(p["compute_ms"] for p in products),
                         "operation_ms": (sum(p["operation_ms"] for p in products)
                                          if all(p["operation_ms"] is not None for p in products) else None),
                         "xt_max_abs_diff_vs_fp64_chain": float(np.max(np.abs(xt - exact))),
                         "top_zone_overlap": len(top_fp64 & top_variant) / args.top}
                records.append(chain)
                xt_maps[(n, variant)] = xt
            grids.append(grid)
            rankings[f"{nx}x{ny}"] = xt_added(acts, xt_maps[(n, variants[-1])], nx, ny, args.top)
        add_speedups(records, ("stage", "n", "product"))
        write_outputs(output, records, grids, rankings, xt_maps, sizes, variants, source, args, binary)
        failed = [r for r in records if r["stage"] == "chain" and not r["validation_passed"]]
        coarse = f"{GRIDS[sizes[0]][0]}x{GRIDS[sizes[0]][1]}"
        print(f"\nTop xT added ({coarse} grid, {variants[-1]}): " +
              ", ".join(f"{r['player']} ({r['team']}) {r['xt_added']}" for r in rankings[coarse][:5]))
        print(f"Results: {output}")
        return 3 if failed else 0
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        print(f"Use case failed: {exc}", file=sys.stderr)
        return 1


def write_outputs(output: Path, records, grids, rankings, xt_maps, sizes, variants, source, args, binary) -> None:
    fields = ["stage", "grid", "n", "product", "variant", "threads", "trials", "products", "validation_passed",
              "max_abs_error", "cpu_ms", "kernel_ms", "operation_ms", "compute_ms", "speedup_vs_serial",
              "xt_max_abs_diff_vs_fp64_chain", "top_zone_overlap"]
    with (output / "usecase_results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    summary = {"dataset": f"StatsBomb Open Data: {source['competition']} {source['season']} ({source['matches']} matches)",
               "binary": str(binary), "variants": variants, "openmp_threads": args.threads,
               "horizon_actions": 2 ** args.steps, "products_per_chain": 2 * args.steps - 1,
               "warmup": args.warmup, "repeats": args.repeats,
               "timing": "compute_ms = cpu_ms (CPU) or resident kernel_ms (CUDA), summed over the chain's products",
               "grids": grids, "xt_added_top_players": rankings,
               "chains": [r for r in records if r["stage"] == "chain"]}
    (output / "usecase_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    try:
        os.environ.setdefault("MPLCONFIGDIR", str(output / ".matplotlib-cache"))
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, len(sizes), figsize=(4.2 * len(sizes), 3.4), squeeze=False)
        for ax, n in zip(axes[0], sizes):
            nx, ny = GRIDS[n]
            image = ax.imshow(xt_maps[(n, variants[-1])].reshape(nx, ny).T, origin="lower", cmap="viridis",
                              extent=(0, PITCH_X, 0, PITCH_Y), aspect="equal")
            ax.set(title=f"xT {nx}x{ny} (N={n})", xlabel="attacking direction  ->", yticks=[])
            fig.colorbar(image, ax=ax, fraction=0.03)
        fig.suptitle(f"Expected Threat, {source['competition']} {source['season']} ({variants[-1]})")
        fig.tight_layout()
        fig.savefig(output / "xt_heatmaps.png", dpi=140)
        plt.close(fig)
        chains = [r for r in records if r["stage"] == "chain"]
        fig, ax = plt.subplots(figsize=(8, 4.8))
        width = 0.8 / max(1, len(variants))
        for i, variant in enumerate(variants):
            times = [next((r["compute_ms"] for r in chains if r["n"] == n and r["variant"] == variant), np.nan) for n in sizes]
            ax.bar(np.arange(len(sizes)) + i * width, times, width, label=variant)
        ax.set_xticks(np.arange(len(sizes)) + width * (len(variants) - 1) / 2,
                      [f"{GRIDS[n][0]}x{GRIDS[n][1]}\nN={n}" for n in sizes])
        ax.set_yscale("log")
        ax.set(ylabel=f"Chain compute time (ms, {2 * args.steps - 1} products)", title="Expected Threat computation time")
        ax.legend()
        fig.tight_layout()
        fig.savefig(output / "xt_chain_time.png", dpi=150)
        plt.close(fig)
    except ImportError:
        print("matplotlib not installed; skipped plots", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
