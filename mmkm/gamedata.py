"""One row per D-I vs D-I game (all seasons) + roster continuity, for the rating engine and game model."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import torvik
from .paths import DATA, FIRST_SEASON, MODEL, PROC, current_season

CACHE = DATA / "cache"


def d1_ids(season: int, tg: pd.DataFrame) -> set:
    return set(torvik.crosswalk(season, tg)["team_id"])


def games_table(refresh: bool = False) -> pd.DataFrame:
    f = CACHE / "games_all.parquet"
    cur = current_season()
    if f.exists() and not refresh:
        old = pd.read_parquet(f)
        seasons = [cur]
        old = old[old["season"] != cur]
    else:
        old, seasons = None, range(FIRST_SEASON, cur + 1)
    tz = pd.read_csv(MODEL / "ncaa_tourney_games.csv", dtype={"game_id": str})
    rows = []
    for s in seasons:
        d = PROC / str(s)
        if not (d / "games.parquet").exists():
            continue
        g = pd.read_parquet(d / "games.parquet")
        tg = pd.read_parquet(d / "team_games.parquet")
        d1 = d1_ids(s, tg)
        tg = tg.assign(poss=(tg["fga"] - tg["oreb"] + tg["tov"] + 0.44 * tg["fta"]))
        h = tg.set_index(["game_id", "team_id"])
        g = g[g["home_id"].isin(d1) & g["away_id"].isin(d1) & (g["home_score"] + g["away_score"] > 0)].copy()
        ph = h.reindex(pd.MultiIndex.from_arrays([g["game_id"], g["home_id"]]))["poss"].to_numpy()
        pa = h.reindex(pd.MultiIndex.from_arrays([g["game_id"], g["away_id"]]))["poss"].to_numpy()
        g["poss"] = np.nanmean(np.c_[ph, pa], axis=1)
        g["minutes"] = 40 + 5 * np.clip(g["n_periods"].fillna(2) - 2, 0, None)
        g["season"] = s
        rows.append(g[["game_id", "season", "date", "season_type", "home_id", "away_id", "home_score", "away_score",
                       "neutral", "conf_game", "venue", "venue_city", "venue_state", "poss", "minutes"]])
    new = pd.concat(rows, ignore_index=True)
    out = new if old is None else pd.concat([old, new], ignore_index=True)
    out["date"] = pd.to_datetime(out["date"])
    out = out.dropna(subset=["poss"])
    out = out[out["poss"] > 40]
    out["tourney"] = out["game_id"].isin(tz["game_id"])
    out = out.sort_values(["date", "game_id"]).reset_index(drop=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    out.to_parquet(f, index=False)
    return out


def continuity(seasons=None) -> pd.DataFrame:
    """Share of last season's team minutes returning (same ESPN athlete id on the same team this season),
    plus minutes-share of incoming D-I transfers (by their previous-season minutes share elsewhere)."""
    cur = current_season()
    seasons = list(seasons or range(FIRST_SEASON + 1, cur + 1))
    out = []
    prev = None
    for s in [seasons[0] - 1] + seasons:
        f = PROC / str(s) / "player_games.parquet"
        if not f.exists():
            prev = None
            continue
        pg = pd.read_parquet(f, columns=["team_id", "athlete_id", "min"])
        pm = pg.groupby(["team_id", "athlete_id"])["min"].sum().reset_index()
        pm["share"] = pm["min"] / pm.groupby("team_id")["min"].transform("sum")
        if prev is not None:
            cur_roster = pm[["team_id", "athlete_id"]]
            ret = prev.merge(cur_roster, on=["team_id", "athlete_id"])
            r = ret.groupby("team_id")["share"].sum().rename("returning")
            moved = prev.rename(columns={"team_id": "old_team"}).merge(cur_roster, on="athlete_id")
            moved = moved[moved["old_team"] != moved["team_id"]]
            t = moved.groupby("team_id")["share"].sum().rename("transfer_in")
            df = pd.concat([r, t], axis=1).fillna(0.0).reset_index()
            df["season"] = s
            out.append(df)
        prev = pm[["team_id", "athlete_id", "share"]]
    return pd.concat(out, ignore_index=True)
