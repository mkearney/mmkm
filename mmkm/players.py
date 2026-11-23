"""Player values (point-in-time) and game-level availability adjustments.

Player value v = box-score impact per 100 on-court possessions (pts/100 relative to an average D-I player),
with coefficients calibrated so a team's minute-weighted player values reproduce its adjusted margin.
Early-season values lean on the player's previous-season value (or replacement level for newcomers).

Availability adjustment for a team in a game (pts/100, team margin scale):
    adj = 5 * sum_i (a_i - p_i) * (s_i / p_i) * (v_i - v_rep)
where s_i is the player's share of team minutes to date, p_i his participation rate (games played / team games),
and a_i whether he plays now (1/0 historically; injury-report probability live). Ratings already reflect the
roster *as it has played*, so only deviations from usual participation move the prediction.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .paths import PROC

RATE_COLS = ["pts", "fga", "fta", "tpa", "ast", "tov", "oreb", "dreb", "stl", "blk", "pf"]
V_REP = -3.0          # replacement-level value (pts/100 vs average)
SHRINK_MIN = 250.0    # minutes of prior weight


def load_player_games(season: int, games: pd.DataFrame) -> pd.DataFrame:
    pg = pd.read_parquet(PROC / str(season) / "player_games.parquet")
    pg = pg.merge(games[["game_id", "date"]], on="game_id", how="inner")
    for c in ("p_on_off_poss", "p_on_def_poss"):
        if c not in pg:
            pg[c] = np.nan
    pg["on_poss"] = (pg["p_on_off_poss"].fillna(0) + pg["p_on_def_poss"].fillna(0)) / 2
    # fall back to minutes-based possessions when stints are missing
    pg["on_poss"] = np.where(pg["on_poss"] > 0, pg["on_poss"], pg["min"] * 1.7)
    pg["played"] = (pg["min"] > 0).astype(float)
    return pg


def season_rates(pg: pd.DataFrame) -> pd.DataFrame:
    a = pg.groupby(["team_id", "athlete_id"]).agg(min=("min", "sum"), poss=("on_poss", "sum"),
                                                   **{c: (c, "sum") for c in RATE_COLS}).reset_index()
    for c in RATE_COLS:
        a[f"r_{c}"] = 100 * a[c] / a["poss"].clip(lower=1)
    a["share"] = a["min"] / a.groupby("team_id")["min"].transform("sum")
    return a


def calibrate(team_em: pd.DataFrame, seasons, games_by_season) -> np.ndarray:
    """Fit beta: team_em ~ 5 * sum_i share_i * (r_i . beta) + c  over team-seasons."""
    X, y = [], []
    for s in seasons:
        a = season_rates(load_player_games(s, games_by_season[s]))
        R = a[[f"r_{c}" for c in RATE_COLS]].clip(upper=200).mul(a["share"], axis=0) * 5
        R["team_id"] = a["team_id"]
        T = R.groupby("team_id").sum()
        em = team_em[team_em["season"] == s].set_index("team_id")["adj_em"]
        j = T.index.intersection(em.index)
        X.append(T.loc[j].to_numpy()); y.append(em.loc[j].to_numpy())
    X, y = np.vstack(X), np.concatenate(y)
    X1 = np.c_[X, np.ones(len(X))]
    lam = np.diag([1.0] * len(RATE_COLS) + [0.0])
    beta = np.linalg.solve(X1.T @ X1 + lam, X1.T @ y)
    return beta


def player_values(a: pd.DataFrame, beta: np.ndarray, prior: pd.Series | None = None) -> pd.Series:
    raw = a[[f"r_{c}" for c in RATE_COLS]].clip(upper=200).to_numpy() @ beta[:-1] + beta[-1] / 5
    pri = np.full(len(a), V_REP)
    if prior is not None:
        pv = prior.reindex(a["athlete_id"]).to_numpy()
        pri = np.where(np.isfinite(pv), pv, V_REP)
    w = a["min"].to_numpy()
    return pd.Series((w * raw + SHRINK_MIN * pri) / (w + SHRINK_MIN), index=a["athlete_id"].to_numpy())


def availability_adjustments(season: int, games: pd.DataFrame, beta: np.ndarray,
                             prior: pd.Series | None = None) -> pd.DataFrame:
    """Point-in-time availability adjustment for each (game, team), using who actually played."""
    pg = load_player_games(season, games).sort_values(["date", "game_id"])
    rows = []
    for tid, t in pg.groupby("team_id"):
        gids = t.drop_duplicates("game_id")[["game_id", "date"]].sort_values("date")
        cum = None
        n_games = 0
        for gid in gids["game_id"]:
            cur = t[t["game_id"] == gid]
            if cum is not None and n_games >= 3:
                a = cum.reset_index()
                a["share"] = a["min"] / a["min"].sum()
                a["p"] = (a["gp"] / n_games).clip(0.05, 1)
                for c in RATE_COLS:
                    a[f"r_{c}"] = 100 * a[c] / a["poss"].clip(lower=1)
                v = player_values(a, beta, prior).to_numpy()
                played = a["athlete_id"].map(cur.groupby("athlete_id")["played"].max()).fillna(0).to_numpy()
                m = a["share"].to_numpy() >= 0.02
                adj = 5 * np.sum(((played - a["p"]) * (a["share"] / a["p"]) * (v - V_REP))[m])
                n_miss = int(np.sum(m & (played == 0) & (a["share"].to_numpy() >= 0.08)))
                rows.append((gid, tid, float(adj), n_miss))
            add = cur.groupby("athlete_id").agg(min=("min", "sum"), poss=("on_poss", "sum"), gp=("played", "max"),
                                                **{c: (c, "sum") for c in RATE_COLS})
            cum = add if cum is None else cum.add(add, fill_value=0)
            n_games += 1
    return pd.DataFrame(rows, columns=["game_id", "team_id", "avail_adj", "n_missing"])
