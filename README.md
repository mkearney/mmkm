# mmkm: NCAA men's basketball modeling

Goal: a daily-refreshing system that (1) predicts the 2027 NCAA tournament bracket and (2) produces power ratings, built only on free data.

Work proceeds step by step:

1. **Team style & identity framework** (built): [design doc](docs/01-team-style-framework.md) · site in `site/`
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
site/  (static GitHub Pages app; data in site/data/*.json)
```

## Running it

```bash
pip install -r requirements.txt
python scripts/ingest.py 2015-2027      # ~45 min once; incremental afterwards
python scripts/build.py                 # adjusted team-season tables for all seasons
python scripts/publish.py --fit         # fit style model + write site/data
python scripts/inspect_model.py         # loadings + archetype examples (for naming)
python scripts/refresh.py               # daily: new games → live season JSON (model not refit)
cd site && python -m http.server        # view locally
```

Factor and archetype names live in `data/model/style_names.json`. Edit that file to rename styles, then run `publish.py`.

## Daily refresh / hosting

`.github/workflows/pages.yml` runs daily at 10:17 UTC. It ingests new games, re-adjusts the live season, projects teams onto the fixed style model, commits `site/data`, and deploys `site/` to GitHub Pages.
One-time setup: **Settings → Pages → Source: GitHub Actions**. Refit the style model once per season.

## Data notes

- ESPN's detailed shot descriptions (pull-up, step-back, driving, floater, distance) and shot coordinates are only populated in recent seasons. The style model is trained on seasons with full coverage. Earlier seasons are projected with those features imputed, with wider uncertainty and lower confidence.
- Barttorvik's CSVs have trailing commas: read them with `index_col=False`.
