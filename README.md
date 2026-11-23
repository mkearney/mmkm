# mmkm: NCAA men's basketball modeling

Goal: a daily-refreshing system that (1) predicts the 2027 NCAA tournament bracket and (2) produces power ratings, built only on free data.

Work proceeds step by step:

1. **Team style & identity framework** (built): [design doc](design/01-team-style-framework.md) · site in `docs/`
2. Matchup-aware game model (style × style interactions, injuries/player quality) → ratings + bracket. *(next)*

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

## Running it

```bash
pip install -r requirements.txt
python scripts/ingest.py 2015-2027      # ~45 min once; incremental afterwards
python scripts/build.py                 # adjusted team-season tables for all seasons
python scripts/publish.py --fit         # fit style model + write docs/data
python scripts/inspect_model.py         # loadings + archetype examples (for naming)
python scripts/refresh.py               # daily: new games → live season JSON (model not refit)
cd docs && python -m http.server        # view locally
```

Factor and archetype names live in `data/model/style_names.json`. Edit that file to rename styles, then run `publish.py`.

## Daily refresh / hosting

GitHub Pages serves `docs/` from `main` (**Settings → Pages → Deploy from a branch → `main` / `/docs`**).
`.github/workflows/refresh.yml` runs daily at 10:17 UTC. It ingests new games, re-adjusts the live season, projects teams onto the fixed style model, and commits `docs/data`; Pages then rebuilds automatically. Refit the style model once per season.

## Data notes

- ESPN's detailed shot descriptions (pull-up, step-back, driving, floater, hook, distance) and shot coordinates exist only from 2025-26 onward. The style model is trained on core features available 2015–2026; the detailed features feed team cards and matchups until enough seasons exist to add them to the model.
- Barttorvik's CSVs have trailing commas: read them with `index_col=False`.
