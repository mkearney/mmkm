"""Daily refresh for the live season: ingest new games -> re-adjust -> project onto the fixed style model -> site JSON.

The style model (factors, archetypes) is NOT refit daily; refit it once a season with build.py + publish.py --fit.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mmkm import torvik  # noqa: E402
from mmkm.paths import MODEL, current_season  # noqa: E402
from mmkm.pipeline import CACHE, build_season, load_season, priors_from  # noqa: E402
from mmkm.style import StyleModel  # noqa: E402
from scripts.ingest import ingest_season  # noqa: E402
from scripts.publish import publish  # noqa: E402


def main(skip_ingest: bool = False):
    cur = current_season()
    if not skip_ingest:
        ingest_season(cur, refresh_recent=True)
        torvik.download(cur, force=True)
    loaded = load_season(cur)
    prev_s = max(int(f.stem.split("_")[-1]) for f in MODEL.glob("team_season_*.parquet"))
    prev = pd.read_parquet(MODEL / f"team_season_{prev_s}.parquet")
    meta_prev = json.loads((MODEL / f"meta_{prev_s}.json").read_text())
    rho = {k: tuple(v) for k, v in json.loads((MODEL / "persistence.json").read_text()).items()}
    teams = sorted(set(loaded[1]["team_id"]))
    pri = priors_from(prev, teams, rho, meta_prev) if prev_s == cur - 1 else None
    df, meta, _ = build_season(cur, priors=pri, loaded=loaded)
    rec, _, _ = build_season(cur, priors=pri, half_life_days=21, loaded=loaded)
    CACHE.mkdir(parents=True, exist_ok=True)
    df.to_parquet(CACHE / f"team_season_{cur}.parquet", index=False)
    model = StyleModel.load(MODEL / "style_model.json")
    publish(model, {cur: df}, {cur: json.loads(json.dumps(meta, default=float))}, recent=rec, only=[cur])
    # step 2: ratings, injuries, predictions, bracket
    from mmkm.export import export_live
    from mmkm.gamedata import games_table
    from mmkm.torvik import espn_directory
    games_table()
    live = export_live(cur, df.reset_index(drop=True), model.transform(df.reset_index(drop=True)), espn_directory())
    print(f"live: {len(live['teams'])} teams, {len(live['games'])} upcoming games")


if __name__ == "__main__":
    main(skip_ingest="--skip-ingest" in sys.argv)
