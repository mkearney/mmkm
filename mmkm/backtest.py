"""Leak-free training table + forward-chained backtest + final game-model fit."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import norm

from .gamemodel import GameModel, build_features, logloss
from .geo import travel
from .paths import DATA, MODEL
from .ratings import RatingEngine, RatingParams

CACHE = DATA / "cache"
ALPHA = 30000.0


def rating_params() -> RatingParams:
    return RatingParams(**json.loads((MODEL / "rating_params.json").read_text()))


def load_continuity():
    from .gamedata import continuity
    f = MODEL / "continuity.parquet"
    c = pd.read_parquet(f) if f.exists() else continuity()
    c["transfer_in"] = c["transfer_in"].clip(0, 1)
    return c


def assemble(max_season: int | None = None):
    G = pd.read_parquet(CACHE / "games_all.parquet")
    if max_season:
        G = G[G["season"] <= max_season]
    G = G.reset_index(drop=True)
    p = rating_params()
    pre = RatingEngine(p).run(G, load_continuity())
    snaps = pd.concat([pd.read_parquet(f) for f in sorted((CACHE / "snaps").glob("snaps_*.parquet"))])
    snaps["asof"] = pd.to_datetime(snaps["asof"])
    avail = pd.concat([pd.read_parquet(f) for f in sorted((CACHE / "avail").glob("avail_*.parquet"))])
    venues = pd.read_csv(MODEL / "venue_geo.csv")
    home = pd.read_csv(MODEL / "team_home_geo.csv", dtype={"team_id": str})
    X = build_features(G, pre, snaps, avail, travel(G, venues, home), p.h)
    return X[X["season"] >= 2016].reset_index(drop=True), G


def backtest(X: pd.DataFrame, first: int = 2019, last: int = 2026) -> dict:
    lines = pd.read_csv(MODEL / "ncaa_tourney_lines.csv", dtype={"game_id": str}).set_index("game_id")["home_line"]
    X = X[X["season"] <= last].reset_index(drop=True)
    y = X["y"].to_numpy()
    P = {k: np.full(len(X), np.nan) for k in ("ratings", "core", "full")}
    for S in range(first, last + 1):
        tr, te = (X["season"] < S).to_numpy(), (X["season"] == S).to_numpy()
        Z = X[["k_margin", "loc"]].to_numpy()
        b = np.linalg.lstsq(Z[tr], y[tr], rcond=None)[0]
        w = np.sqrt(X["poss"].to_numpy() / 68)
        s0 = np.sqrt(np.mean(((y - Z @ b) / w)[tr] ** 2))
        P["ratings"][te] = norm.cdf((Z @ b)[te] / (s0 * w[te]))
        P["core"][te] = GameModel(use_style=False).fit(X[tr]).predict(X[te])[2]
        P["full"][te] = GameModel(alpha_style=ALPHA).fit(X[tr]).predict(X[te])[2]
    ev = (X["season"] >= first).to_numpy()
    tz = X["tourney"].to_numpy()
    line = X["game_id"].map(lines).to_numpy(dtype=float)
    hl = ev & tz & np.isfinite(line)
    lm = -line
    sl = np.sqrt(np.nanmean((y[hl] - lm[hl]) ** 2))
    pl = norm.cdf(lm / sl)
    acc = lambda p, m: float(np.mean((p[m] > 0.5) == (y[m] > 0)))  # noqa: E731
    out = dict(seasons=[first, last], n_games=int(ev.sum()), n_tourney=int((ev & tz).sum()), n_lines=int(hl.sum()),
               models={})
    for k, p in P.items():
        out["models"][k] = dict(all_ll=logloss(y[ev], p[ev]), all_acc=acc(p, ev),
                                t_ll=logloss(y[ev & tz], p[ev & tz]), t_acc=acc(p, ev & tz),
                                line_games_ll=logloss(y[hl], p[hl]))
    out["models"]["closing_line"] = dict(line_games_ll=logloss(y[hl], pl[hl]), t_acc_line=acc(pl, hl))
    by_season = []
    for S in range(first, last + 1):
        m = ev & tz & (X["season"] == S).to_numpy()
        if m.sum():
            by_season.append(dict(season=S, n=int(m.sum()), full=logloss(y[m], P["full"][m]),
                                  ratings=logloss(y[m], P["ratings"][m])))
    out["tourney_by_season"] = by_season
    return out


def train_final(X: pd.DataFrame) -> GameModel:
    import pickle
    m = GameModel(alpha_style=ALPHA).fit(X)
    core = GameModel(use_style=False).fit(X)
    (MODEL / "game_model.json").write_text(json.dumps(m.to_json()))
    (MODEL / "game_model_core.json").write_text(json.dumps(core.to_json()))
    with open(MODEL / "game_models.pkl", "wb") as fh:
        pickle.dump({"full": m, "core": core}, fh)
    return m
