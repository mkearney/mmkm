# mmkm: NCAA men's basketball modeling

A daily-refreshing NCAA men's basketball system built only on free data: **power ratings**, **game predictions**, the **2027 bracket**, and data-driven **team identities**.

Site: https://mkearney.github.io/mmkm/ (GitHub Pages from `docs/`)

Work proceeds step by step:

1. **Team style & identity framework** (built): [design doc](design/01-team-style-framework.md) · site in `docs/`
2. **Game model, ratings, injuries & bracket** (built): [design + results](design/02-game-model.md)

## What step 1 does

For every D-I team-season (2015 to today) it produces **offensive, defensive and personnel identities**:
continuous style dimensions (found by factor analysis, named by hand) plus soft archetype memberships,
with uncertainty, supporting evidence, strengths, vulnerabilities, matchup notes and recent-form changes.
Team quality is removed before style is computed.

```
ESPN API (scoreboard + summary)  ──► scripts/ingest.py  ──► data/processed/<season>/{games,team_games,player_games,lineups}.parquet
Barttorvik CSVs (players/teams)  ──► mmkm/torvik.py (team crosswalk, heights, roles, recruiting)
                                         │
mmkm/features.py   ~32 style rates per game, written from the offense's side (+ execution rates)
mmkm/adjust.py     opponent + venue adjustment, empirical-Bayes shrinkage, posterior SDs
mmkm/roster.py     usage structure, depth, lineup stability, star on/off, size & role mix
mmkm/pipeline.py   season table (two passes: persistence priors from last season)
mmkm/style.py      quality residualization → varimax factor analysis → Gaussian-mixture archetypes
mmkm/cards.py      human layer: names, evidence, strengths/vulnerabilities, matchups, confidence
                                         │
docs/  (static GitHub Pages site; data in docs/data/*.json)
```

## Step 2 in one paragraph

A Kalman/Glicko-style **dynamic rating** (offense, defense, tempo with uncertainty; season carryover by returning minutes)
feeds a regularized, antisymmetric **game model** that adds travel to the venue, rest, **player availability**
(Covers + Rotowire injury feeds, missed-game detection, `overrides/injuries.yaml`), style main effects and learned
offense × defense interactions. **Power** = average predicted neutral margin vs. every D-I team. The **bracket**
(2027: 76 teams, 12 Opening Round games) is projected until Selection Sunday, then read from ESPN; advancement odds are exact.
Backtest 2019–2026 (forward-chained): log loss 0.533 on all games; on NCAA tournament games the model is level with the
closing betting line (0.557 vs 0.557 on the 334 games with a line).

## Running it

```bash
pip install -r requirements.txt
python scripts/ingest.py 2015-2027      # ~45 min once; incremental afterwards
python scripts/build.py                 # adjusted team-season tables for all seasons
python scripts/publish.py --fit         # fit style model + write docs/data
python scripts/inspect_model.py         # loadings + archetype examples (for naming)
python scripts/build_snapshots.py 2016-2026   # point-in-time style snapshots (training)
python scripts/build_availability.py 2016-2027 # point-in-time availability (training)
python scripts/label_tourney.py 2015-2026      # NCAA tournament games, rounds, regions
python scripts/train.py                 # backtest + fit the game model (data/model/game_models.pkl)
python scripts/refresh.py               # daily: new games → ratings, injuries, predictions, bracket, site JSON
cd docs && python -m http.server        # view locally
```

Factor and archetype names live in `data/model/style_names.json`. Edit that file to rename styles, then run `publish.py`.

Manual controls: `overrides/injuries.yaml` (force a player's availability), `overrides/bracket_2027.yaml` (sites, Final Four pairings, hand-entered bracket).

Season rollover (once, after the title game): `build.py` → `publish.py --fit` → `train.py`, then save the end-of-season rating state, player values and continuity into `data/model/` (see `mmkm/ratings.py::save_state`).

## Daily refresh / hosting

GitHub Pages serves `docs/` from `main` (**Settings → Pages → Deploy from a branch → `main` / `/docs`**).
`.github/workflows/refresh.yml` runs daily at 10:17 UTC. It ingests new games, re-adjusts the live season, projects teams onto the fixed style model, and commits `docs/data`; Pages then rebuilds automatically. Refit the style model once per season.

## Data notes

- ESPN's detailed shot descriptions (pull-up, step-back, driving, floater, hook, distance) and shot coordinates exist only from 2025-26 onward. The style model is trained on core features available 2015–2026; the detailed features feed team cards and matchups until enough seasons exist to add them to the model.
- Barttorvik's CSVs have trailing commas: read them with `index_col=False`.
