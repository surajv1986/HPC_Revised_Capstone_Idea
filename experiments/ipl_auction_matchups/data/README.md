# Prepared data

Aggregated from [Cricsheet](https://cricsheet.org) ball-by-ball data, made available under the
[Open Data Commons Attribution License (ODC-BY 1.0)](https://opendatacommons.org/licenses/by/1-0/).
Built by `../prepare_data.py` from the men's JSON zips of 12 competitions (see `summary.json`).

| File | Contents |
|---|---|
| `matchups.csv` | balls, runs off the bat and bowler-credited dismissals per (season, league, phase, batter, bowler) |
| `batters.csv`, `bowlers.csv` | player registry: display name, Cricsheet id, seasons, teams, leagues, volume |
| `leagues.csv` | competition codes and names |
| `summary.json` | totals per competition, seasons, source |

The raw zips go in `raw/cricsheet/` (git-ignored). Run `make data` after adding newer zips.
