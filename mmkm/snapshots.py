"""Point-in-time team snapshots (ratings + style factor scores) for leak-free game modeling."""
from __future__ import annotations

import json
from datetime import timedelta

import numpy as np
import pandas as pd

from .paths import MODEL
from .pipeline import CACHE, build_season, load_season, priors_from
from .style import StyleModel

SNAP_COLS = ["season", "asof", "team_id", "games", "adj_o", "adj_d", "adj_em", "tempo",
             "off_ppp_sd", "def_ppp_sd"]


def snapshot_dates(season: int, tg_dates: pd.Series, tourney_start: str | None, every_days: int = 14):
    start = pd.Timestamp(f"{season - 1}-12-01")
    end = pd.Timestamp(tourney_start) - timedelta(days=1) if tourney_start else tg_dates.max()
    ds = list(pd.date_range(start, end, freq=f"{every_days}D"))
    if tourney_start:
        ds.append(end)  # Selection-Sunday-ish snapshot (day before the First Four)
    return sorted(set(ds))


def flatten(df: pd.DataFrame, tr: dict, full: bool = False) -> pd.DataFrame:
    keep = [c for c in SNAP_COLS if c in df]
    if full:  # raw opponent-adjusted tendencies + execution (offense & defense) and roster features
        from .roster import ROSTER_FEATURES
        keep += [c for c in df.columns if c.startswith(("off_", "def_")) and not c.endswith("_sd")]
        keep += [c for c in ROSTER_FEATURES if c in df.columns]
    out = df[list(dict.fromkeys(keep))].copy()
    for b, res in tr.items():
        p = {"offense": "of", "defense": "df", "roster": "ro"}[b]
        for k in range(res["scores"].shape[1]):
            out[f"{p}{k}"] = res["scores"][:, k]
            out[f"{p}{k}_sd"] = res["sd"][:, k]
    return out


def season_snapshots(season: int, every_days: int = 14, full: bool = False) -> pd.DataFrame:
    model = StyleModel.load(MODEL / "style_model.json")
    rho = {k: tuple(v) for k, v in json.loads((MODEL / "persistence.json").read_text()).items()}
    loaded = load_season(season)
    pri = None
    pf = CACHE / f"team_season_{season - 1}.parquet"
    if pf.exists():
        prev = pd.read_parquet(pf)
        meta_prev = json.loads((CACHE / f"meta_{season - 1}.json").read_text())
        pri = priors_from(prev, sorted(set(loaded[1]["team_id"])), rho, meta_prev)
    tz = pd.read_csv(MODEL / "ncaa_tourney_games.csv", dtype={"game_id": str})
    ts = tz.loc[tz["season"] == season, "date"].min() if (tz["season"] == season).any() else None
    snaps = []
    for d in snapshot_dates(season, loaded[2]["date"], ts, every_days):
        df, meta, _ = build_season(season, asof=str(d.date()), priors=pri, loaded=loaded)
        df = df[df["games"] > 0].reset_index(drop=True)
        df["asof"] = d
        snaps.append(flatten(df, model.transform(df), full=full))
    return pd.concat(snaps, ignore_index=True)
