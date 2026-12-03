#!/usr/bin/env python3
"""Pre-aggregate T20 ball-by-ball data for the C++ auction engine.

Two input modes, chosen automatically:

1. Multi-league (preferred). Put Cricsheet JSON zips, or the folders they extract
   to, in data/raw/cricsheet/, e.g.
   ipl_male_json.zip, bbl_male_json.zip, psl_male_json.zip, cpl_male_json.zip,
   sat_male_json.zip, ilt_male_json.zip, mlc_male_json.zip, ntb_male_json.zip,
   bpl_male_json.zip, lpl_male_json.zip, ssm_male_json.zip, t20s_male_json.zip
   (from https://cricsheet.org/downloads/). Players are keyed by Cricsheet's
   registry id, so the same person is merged across leagues.
2. IPL only (fallback). If no zips are present, the IPL flat CSVs are fetched
   from the Cricsheet-derived mirror github.com/ritesh-ojha/IPL-DATASET.

Outputs in data/:
  matchups.csv  bat_id,bowl_id,season,phase,league,balls,runs,outs
  batters.csv   id,name,balls,runs,outs,first_season,last_season,last_team,leagues,ipl_balls,ipl_last_team
  bowlers.csv   (same columns)
  leagues.csv   id,code,name,matches,balls_faced
  summary.json

Counting rules: a wide is not a ball faced (a no-ball is); runs are off the bat;
outs are dismissals credited to the bowler; phase from the over number
(0-5 powerplay, 6-14 middle, 15-19 death); super overs are skipped. Men's
matches only. T20 internationals are limited to games between ICC full members
unless --all-t20i is given. Standard library only.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

MIRROR = "https://raw.githubusercontent.com/ritesh-ojha/IPL-DATASET/main/csv"
MIRROR_FILES = {"balls": "Ball_By_Ball_Match_Data.csv", "matches": "Match_Info.csv"}
BOWLER_WICKETS = {"bowled", "caught", "caught and bowled", "lbw", "stumped", "hit wicket"}
LEAGUES = {
    "ipl": "IPL", "bbl": "BBL", "psl": "PSL", "cpl": "CPL", "sat": "SA20", "ilt": "ILT20", "mlc": "MLC",
    "ntb": "T20 Blast", "bpl": "BPL", "lpl": "LPL", "ssm": "Super Smash", "t20s": "T20I", "it20s": "T20I",
}
FULL_MEMBERS = {"Afghanistan", "Australia", "Bangladesh", "England", "India", "Ireland", "New Zealand", "Pakistan",
                "South Africa", "Sri Lanka", "West Indies", "Zimbabwe"}


def phase_of(over: int) -> int:
    return 0 if over < 6 else (1 if over < 15 else 2)


class Collector:
    """Accumulates matchup cells and per-player totals, keyed by a player key."""

    def __init__(self) -> None:
        self.cells = defaultdict(lambda: [0, 0, 0])  # (bat, bowl, season, phase, league) -> balls, runs, outs
        self.players = {"bat": {}, "bowl": {}}
        self.names: dict[str, set] = defaultdict(set)  # key -> names seen
        self.leagues: dict[str, list] = {}  # code -> [matches, deliveries]

    def _touch(self, kind, key, season, date, team, league, runs, out):
        p = self.players[kind].get(key)
        if p is None:
            p = self.players[kind][key] = {"balls": 0, "runs": 0, "outs": 0, "first": season, "last": season,
                                           "last_date": "", "last_team": team, "leagues": defaultdict(int),
                                           "ipl_balls": 0, "ipl_date": "", "ipl_team": ""}
        p["balls"] += 1
        p["runs"] += runs
        p["outs"] += out
        p["first"] = min(p["first"], season)
        p["last"] = max(p["last"], season)
        p["leagues"][league] += 1
        if date >= p["last_date"]:
            p["last_date"], p["last_team"] = date, team
        if league == "ipl":
            p["ipl_balls"] += 1
            if date >= p["ipl_date"]:
                p["ipl_date"], p["ipl_team"] = date, team

    def ball(self, *, bat, bowl, bat_name, bowl_name, season, date, over, league, runs, out, bat_team, bowl_team):
        self.names[bat].add(bat_name)
        self.names[bowl].add(bowl_name)
        c = self.cells[(bat, bowl, season, phase_of(over), league)]
        c[0] += 1
        c[1] += runs
        c[2] += out
        self._touch("bat", bat, season, date, bat_team, league, runs, out)
        self._touch("bowl", bowl, season, date, bowl_team, league, runs, out)
        self.leagues[league][1] += 1  # balls faced (wides excluded)


EVENT_KEYWORDS = [  # fallback when the folder name does not say which competition a file is from
    ("indian premier league", "ipl"), ("big bash", "bbl"), ("pakistan super league", "psl"),
    ("caribbean premier league", "cpl"), ("sa20", "sat"), ("international league t20", "ilt"),
    ("major league cricket", "mlc"), ("t20 blast", "ntb"), ("bangladesh premier league", "bpl"),
    ("lanka premier league", "lpl"), ("super smash", "ssm"),
]


def code_from_name(name: str) -> str | None:
    code = name.lower().split("_")[0]
    return code if code in LEAGUES else None


def infer_code(info: dict) -> str | None:
    event = str(info.get("event", {}).get("name", "")).lower()
    for key, code in EVENT_KEYWORDS:
        if key in event:
            return code
    if info.get("team_type") == "international" or info.get("match_type") == "IT20":
        return "t20s"
    return None


def iter_matches(root: Path):
    """Yield (source label, competition code or None, raw JSON bytes) from zips and extracted folders."""
    for zp in sorted(root.rglob("*_json.zip")):
        with zipfile.ZipFile(zp) as zf:
            for name in zf.namelist():
                if name.endswith(".json"):
                    yield zp.name, code_from_name(zp.name), zf.read(name)
    for jp in sorted(root.rglob("*.json")):
        code = next((c for c in (code_from_name(p.name) for p in jp.relative_to(root).parents if p.name) if c), None)
        top = jp.relative_to(root).parts[0] if len(jp.relative_to(root).parts) > 1 else root.name
        yield top, code, jp.read_bytes()


def collect_json(root: Path, all_t20i: bool, col: Collector) -> None:
    kept = defaultdict(int)
    skipped_unknown = 0
    seen = set()
    for label, code, raw in iter_matches(root):
        m = json.loads(raw)
        info = m["info"]
        code = code or infer_code(info)
        if code is None:
            skipped_unknown += 1
            continue
        if info.get("gender") != "male" or info.get("match_type") not in ("T20", "IT20"):
            continue
        teams = info["teams"]
        if code in ("t20s", "it20s") and not all_t20i and not set(teams) <= FULL_MEMBERS:
            continue
        date = info["dates"][0]
        key = (date, tuple(sorted(teams)), info.get("event", {}).get("match_number"), code)
        if key in seen:  # same match present as both a zip and an extracted file
            continue
        seen.add(key)
        col.leagues.setdefault(code, [0, 0])
        col.leagues[code][0] += 1
        kept[label] += 1
        registry = info.get("registry", {}).get("people", {})
        season = int(date[:4])
        for inn in m.get("innings", []):
            if inn.get("super_over"):
                continue
            bat_team = inn["team"]
            bowl_team = teams[1] if teams[0] == bat_team else teams[0]
            for over in inn.get("overs", []):
                for d in over["deliveries"]:
                    if d.get("extras", {}).get("wides"):
                        continue
                    batter, bowler = d["batter"], d["bowler"]
                    out = int(any(w.get("kind") in BOWLER_WICKETS and w.get("player_out") == batter
                                  for w in d.get("wickets", [])))
                    col.ball(bat=registry.get(batter, "name:" + batter), bowl=registry.get(bowler, "name:" + bowler),
                             bat_name=batter, bowl_name=bowler, season=season, date=date, over=over["over"],
                             league=code, runs=d["runs"]["batter"], out=out, bat_team=bat_team, bowl_team=bowl_team)
    for label, n in sorted(kept.items()):
        print(f"  {label}: {n} matches kept")
    if skipped_unknown:
        print(f"  skipped {skipped_unknown} files whose competition could not be identified")


def download_mirror(raw_dir: Path, force: bool) -> dict[str, Path]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for key, name in MIRROR_FILES.items():
        dest = raw_dir / name
        if force or not dest.exists() or dest.stat().st_size == 0:
            url = f"{MIRROR}/{name}"
            print(f"downloading {url}")
            tmp = dest.with_suffix(".part")
            with urllib.request.urlopen(url, timeout=120) as resp, open(tmp, "wb") as out:
                while chunk := resp.read(1 << 20):
                    out.write(chunk)
            tmp.replace(dest)
        paths[key] = dest
    return paths


def collect_ipl_mirror(paths: dict[str, Path], col: Collector) -> None:
    matches = {}
    with open(paths["matches"], newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            matches[row["match_number"]] = (row["match_date"], (row["team1"], row["team2"]))
    col.leagues["ipl"] = [len(matches), 0]
    with open(paths["balls"], newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            m = matches.get(row["ID"])
            if m is None or row["ExtraType"] == "wides":
                continue
            date, teams = m
            batter, bowler = row["Batter"], row["Bowler"]
            out = int(row["IsWicketDelivery"] == "1" and row["Kind"] in BOWLER_WICKETS and row["PlayerOut"] == batter)
            bat_team = row["BattingTeam"]
            col.ball(bat="name:" + batter, bowl="name:" + bowler, bat_name=batter, bowl_name=bowler,
                     season=int(date[:4]), date=date, over=int(row["Overs"]), league="ipl",
                     runs=int(row["BatsmanRun"]), out=out, bat_team=bat_team,
                     bowl_team=teams[1] if teams[0] == bat_team else teams[0])


def display_names(col: Collector) -> dict[str, str]:
    """One display name per player key; identical names for different people get a suffix."""
    base = {k: sorted(v)[0] for k, v in col.names.items()}
    owners = defaultdict(list)
    for k, n in base.items():
        owners[n].append(k)
    out = {}
    for n, keys in owners.items():
        for k in keys:
            out[k] = n if len(keys) == 1 else f"{n} [{k.replace('name:', '')[:6]}]"
    return out


def write_outputs(col: Collector, out_dir: Path, source: str) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    names = display_names(col)
    league_codes = sorted(col.leagues, key=lambda c: (c != "ipl", -col.leagues[c][1]))
    league_id = {c: i for i, c in enumerate(league_codes)}
    with open(out_dir / "leagues.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "code", "name", "matches", "balls_faced"])
        for c in league_codes:
            w.writerow([league_id[c], c, LEAGUES[c], *col.leagues[c]])

    ids = {}
    for kind, fname in (("bat", "batters.csv"), ("bowl", "bowlers.csv")):
        keys = sorted(col.players[kind], key=lambda k: (-col.players[kind][k]["balls"], names[k]))
        ids[kind] = {k: i for i, k in enumerate(keys)}
        with open(out_dir / fname, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["id", "name", "balls", "runs", "outs", "first_season", "last_season", "last_team", "leagues",
                        "ipl_balls", "ipl_last_team"])
            for k in keys:
                p = col.players[kind][k]
                lg = ";".join(LEAGUES[c] for c, _ in sorted(p["leagues"].items(), key=lambda t: -t[1]))
                w.writerow([ids[kind][k], names[k], p["balls"], p["runs"], p["outs"], p["first"], p["last"],
                            p["last_team"], lg, p["ipl_balls"], p["ipl_team"]])

    with open(out_dir / "matchups.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["bat_id", "bowl_id", "season", "phase", "league", "balls", "runs", "outs"])
        rows = [(ids["bat"][b], ids["bowl"][o], s, p, league_id[lg], *v) for (b, o, s, p, lg), v in col.cells.items()]
        rows.sort()
        w.writerows(rows)

    seasons = sorted({k[2] for k in col.cells})
    summary = {
        "source": source,
        "leagues": {LEAGUES[c]: {"matches": col.leagues[c][0], "balls_faced": col.leagues[c][1]} for c in league_codes},
        "matches": sum(v[0] for v in col.leagues.values()),
        "balls_faced": sum(v[1] for v in col.leagues.values()),
        "batters": len(ids["bat"]),
        "bowlers": len(ids["bowl"]),
        "matchup_cells": len(col.cells),
        "seasons": [seasons[0], seasons[-1]],
        "phases": ["powerplay", "middle", "death"],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cricsheet-dir", default="data/raw/cricsheet", type=Path)
    ap.add_argument("--raw-dir", default="data/raw", type=Path, help="where the IPL mirror CSVs are cached")
    ap.add_argument("--out-dir", default="data", type=Path)
    ap.add_argument("--all-t20i", action="store_true", help="keep T20Is involving associate nations")
    ap.add_argument("--ipl-only", action="store_true", help="ignore league zips and use the IPL mirror")
    ap.add_argument("--force-download", action="store_true")
    args = ap.parse_args()

    col = Collector()
    has_json = args.cricsheet_dir.exists() and (any(args.cricsheet_dir.rglob("*_json.zip"))
                                                 or any(args.cricsheet_dir.rglob("*.json")))
    if has_json and not args.ipl_only:
        print(f"Multi-league mode: Cricsheet JSON under {args.cricsheet_dir}")
        collect_json(args.cricsheet_dir, args.all_t20i, col)
        if "ipl" not in col.leagues:
            print("  note: no IPL matches found - add ipl_male_json.zip (or its extracted folder)", file=sys.stderr)
        source = "Cricsheet JSON (cricsheet.org, ODC-BY)"
    else:
        print("IPL-only mode (no Cricsheet zips found)")
        try:
            paths = download_mirror(args.raw_dir, args.force_download)
        except OSError as exc:
            print(f"download failed: {exc}\nPlace {MIRROR_FILES['balls']} and {MIRROR_FILES['matches']} in "
                  f"{args.raw_dir}, or Cricsheet zips in {args.cricsheet_dir}.", file=sys.stderr)
            return 1
        collect_ipl_mirror(paths, col)
        source = "Cricsheet via github.com/ritesh-ojha/IPL-DATASET"
    if not col.cells:
        print("no deliveries collected", file=sys.stderr)
        return 1
    print(json.dumps(write_outputs(col, args.out_dir, source), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
