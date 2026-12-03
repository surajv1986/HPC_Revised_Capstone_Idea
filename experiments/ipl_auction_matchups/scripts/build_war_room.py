#!/usr/bin/env python3
"""Build the auction war-room page (one self-contained HTML file).

Reads the engine's look-alike lists for every preset lens and the player tables,
packs them into compact JSON and injects that into scripts/war_room_template.html.
Standard library only, like prepare_data.py.

    make war-room                    # sweep with --topk 20 into results/war_room/, then this script
    python3 scripts/build_war_room.py --looks results/lookalikes_by_lens.csv   # reuse an existing sweep

The page needs no server and no Python: open results/war_room/war_room.html in a browser.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent


def read_players(path: Path) -> tuple[list[list], dict[str, int]]:
    rows, index = [], {}
    with path.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            index[r["name"]] = len(rows)
            rows.append([
                r["name"], r["last_team"], r["ipl_last_team"], r["leagues"],
                int(r["last_season"]), int(float(r["balls"])), int(float(r["ipl_balls"] or 0)),
            ])
    return rows, index


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--looks", default=None,
                    help="lookalikes_by_lens.csv (default: results/war_room/, else results/)")
    ap.add_argument("--sweep", default=str(HERE / "results" / "lens_sweep.csv"),
                    help="lens_sweep.csv whose refresh times are shown on the lens chips")
    ap.add_argument("--data", default=str(HERE / "data"))
    ap.add_argument("--template", default=str(HERE / "scripts" / "war_room_template.html"))
    ap.add_argument("--out", default=str(HERE / "results" / "war_room" / "war_room.html"))
    ap.add_argument("--topk", type=int, default=20, help="look-alikes kept per player and lens")
    a = ap.parse_args()

    looks = Path(a.looks) if a.looks else next(
        (p for p in (HERE / "results" / "war_room" / "lookalikes_by_lens.csv",
                     HERE / "results" / "lookalikes_by_lens.csv") if p.exists()), None)
    if looks is None or not looks.exists():
        raise SystemExit("No lookalikes_by_lens.csv found - run `make war-room` or the notebook's section 0 first.")

    data = Path(a.data)
    players = {"batter": read_players(data / "batters.csv"), "bowler": read_players(data / "bowlers.csv")}

    # lens -> role -> player index -> [lens balls, [(rank, match index, cosine)]]
    packed: dict = defaultdict(lambda: defaultdict(dict))
    lens_order: list[str] = []
    max_rank = 0
    with looks.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            lens, role = r["lens"], r["role"]
            if lens not in lens_order:
                lens_order.append(lens)
            rank = int(r["rank"])
            max_rank = max(max_rank, rank)
            if rank > a.topk:
                continue
            idx = players[role][1]
            pi, mi = idx[r["player"]], idx[r["match"]]
            entry = packed[lens][role].setdefault(pi, [round(float(r["player_lens_balls"] or 0)), []])
            entry[1].append((rank, mi, round(float(r["cosine"]) * 10000)))

    lenses = {name: {"name": name} for name in lens_order}
    sweep_device = ""
    if Path(a.sweep).exists():
        with open(a.sweep, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["lens"] in lenses:
                    lenses[r["lens"]].update(desc=r["description"], refresh_ms=float(r["refresh_ms"]),
                                             gemm_ms=float(r["gemm_ms"]), gflop=float(r["gflop"]),
                                             kernel=r.get("kernel", ""))
                    sweep_device = r.get("device", sweep_device)

    roles = {}
    for role, (rows, _) in players.items():
        L = {}
        for lens in lens_order:
            flat = []
            for pi, (balls, lst) in packed[lens][role].items():
                lst.sort()
                rec = [pi, balls]
                for _, mi, c in lst:
                    rec += [mi, c]
                flat.append(rec)
            L[lens] = flat
        roles[role] = {"p": rows, "L": L}

    payload = {
        "meta": {"built_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
                 "topk": min(a.topk, max_rank), "source": looks.name,
                 "sweep_device": sweep_device,
                 "max_season": max(r[4] for r in players["batter"][0])},
        "lenses": [lenses[n] for n in lens_order],
        "roles": roles,
    }
    blob = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    html = Path(a.template).read_text(encoding="utf-8").replace("__WAR_ROOM_DATA__", blob)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    n = sum(len(v) for r in roles.values() for v in r["L"].values())
    print(f"Wrote {out} ({out.stat().st_size / 1e6:.1f} MB): {len(lens_order)} lenses, {n:,} player lists, "
          f"top-{payload['meta']['topk']} each, from {looks}")


if __name__ == "__main__":
    main()
