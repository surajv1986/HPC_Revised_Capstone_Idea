#!/usr/bin/env python3
"""How stable are the look-alike lists when the lens changes?  A quality check that needs no ground truth.

For every pair of lenses and every player profiled in both, compare the top-K look-alike sets: mean overlap
(shared names / K) against the overlap expected from picking K candidates at random from the players both lenses rank.
Input : results/war_room/lookalikes_by_lens.csv  (top-20 per player and lens, from `make war-room`)
Output: results/ranking_stability.csv, and a short table on stdout.
Usage : python3 scripts/ranking_stability.py [--k 5] [--input ...] [--output ...]
"""
import argparse, collections, csv, itertools, statistics
from pathlib import Path

here = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--input", default=str(here / "results/war_room/lookalikes_by_lens.csv"))
ap.add_argument("--output", default=str(here / "results/ranking_stability.csv"))
ap.add_argument("--k", type=int, default=5)
a = ap.parse_args()

top = collections.defaultdict(dict)          # (lens, role) -> player -> [matches in rank order]
with open(a.input, newline="") as f:
    for r in csv.DictReader(f):
        if int(r["rank"]) <= a.k:
            top[(r["lens"], r["role"])].setdefault(r["player"], []).append(r["match"])
lenses = sorted({l for l, _ in top})
rows = []
for role in ("batter", "bowler"):
    for l1, l2 in itertools.combinations(lenses, 2):
        p1, p2 = top.get((l1, role), {}), top.get((l2, role), {})
        common = sorted(set(p1) & set(p2))
        if len(common) < 20:
            continue
        ov = [len(set(p1[p]) & set(p2[p])) / a.k for p in common]
        chance = a.k / max(1, len(common) - 1)                 # expected overlap of two random K-sets among the shared players
        rows.append({"role": role, "lens_a": l1, "lens_b": l2, "players_in_both": len(common), "k": a.k,
                     "mean_overlap": round(statistics.mean(ov), 4), "share_with_any_overlap": round(sum(o > 0 for o in ov) / len(ov), 4),
                     "chance_overlap": round(chance, 5), "ratio_to_chance": round(statistics.mean(ov) / chance, 1)})
with open(a.output, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f"{'role':7s} {'lens A':22s} {'lens B':22s} players  overlap@{a.k}  chance  x chance")
for r in sorted(rows, key=lambda r: (r["role"], -r["mean_overlap"])):
    print(f"{r['role']:7s} {r['lens_a']:22s} {r['lens_b']:22s} {r['players_in_both']:7d}  {r['mean_overlap']:9.3f}  {r['chance_overlap']:6.4f}  {r['ratio_to_chance']:7.1f}")
