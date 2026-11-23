"""Step 2 backtest: forward-chained (train < S, test S) for S = 2019..2026.

Models:  K  = dynamic rating + home only
         C  = K + ridge snapshot rating + travel + rest + availability (core)
         F  = C + style main effects + offense x defense interactions (full)
Benchmark: closing/consensus spread on NCAA tournament games (ESPN pickcenter; 2024-25 missing).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mmkm.gamemodel import GameModel, build_features, logloss  # noqa: E402
from mmkm.geo import travel  # noqa: E402
from mmkm.ratings import RatingEngine, RatingParams  # noqa: E402

CACHE, MODEL = ROOT / "data/cache", ROOT / "data/model"


def assemble(max_season=2026):
    G = pd.read_parquet(CACHE / "games_all.parquet")
    G = G[G["season"] <= max_season].reset_index(drop=True)
    C = pd.read_parquet(CACHE / "continuity.parquet"); C["transfer_in"] = C["transfer_in"].clip(0, 1)
    p = RatingParams(**json.loads((MODEL / "rating_params.json").read_text()))
    pre = RatingEngine(p).run(G, C)
    snaps = pd.concat([pd.read_parquet(f) for f in sorted((CACHE / "snaps").glob("snaps_*.parquet"))])
    snaps["asof"] = pd.to_datetime(snaps["asof"])
    avail = pd.concat([pd.read_parquet(f) for f in sorted((CACHE / "avail").glob("avail_*.parquet"))])
    venues = pd.read_csv(MODEL / "venue_geo.csv"); home = pd.read_csv(MODEL / "team_home_geo.csv", dtype={"team_id": str})
    X = build_features(G, pre, snaps, avail, travel(G, venues, home), p.h)
    X = X[X["season"] >= 2016].reset_index(drop=True)
    return X, G


def main():
    X, G = assemble()
    lines = pd.read_csv(MODEL / "ncaa_tourney_lines.csv", dtype={"game_id": str}).set_index("game_id")["home_line"]
    X["line"] = X["game_id"].map(lines)
    alpha = float(sys.argv[1]) if len(sys.argv) > 1 else 3000.0
    models = {"K ratings+home": dict(cols=["k_margin", "loc"]), "C core": dict(style=False), "F full (style)": dict(style=True)}
    P = {k: np.full(len(X), np.nan) for k in models}
    MU = {k: np.full(len(X), np.nan) for k in models}
    for S in range(2019, 2027):
        tr, te = (X["season"] < S).to_numpy(), (X["season"] == S).to_numpy()
        for k, spec in models.items():
            if "cols" in spec:
                Z = X[spec["cols"]].to_numpy()
                b = np.linalg.lstsq(Z[tr], X["y"].to_numpy()[tr], rcond=None)[0]
                mu = Z @ b
                s0 = np.sqrt(np.mean(((X["y"] - mu)[tr] / np.sqrt(X["poss"][tr] / 68)) ** 2))
                MU[k][te] = mu[te]; P[k][te] = norm.cdf(mu[te] / (s0 * np.sqrt(X["poss"][te] / 68)))
            else:
                m = GameModel(alpha_style=alpha, use_style=spec["style"]).fit(X[tr])
                mu, sig, p = m.predict(X[te]); MU[k][te] = mu; P[k][te] = p
    y = X["y"].to_numpy()
    ev = (X["season"] >= 2019).to_numpy()
    tz = X["tourney"].to_numpy()
    print(f"{ev.sum()} test games 2019-2026, {int((ev & tz).sum())} NCAA tournament games\n")
    print(f"{'model':<18}{'ALL ll':>9}{'rmse':>7}{'acc':>7}   {'TOURNEY ll':>11}{'rmse':>7}{'acc':>7}")
    for k in models:
        a, t = ev, ev & tz
        print(f"{k:<18}{logloss(y[a], P[k][a]):>9.4f}{np.sqrt(np.mean((y[a]-MU[k][a])**2)):>7.2f}{np.mean((P[k][a]>.5)==(y[a]>0)):>7.3f}"
              f"   {logloss(y[t], P[k][t]):>11.4f}{np.sqrt(np.mean((y[t]-MU[k][t])**2)):>7.2f}{np.mean((P[k][t]>.5)==(y[t]>0)):>7.3f}")
    # Betting-line benchmark on tourney games that have a line
    hl = ev & tz & X["line"].notna().to_numpy()
    lm = -X["line"].to_numpy()
    sl = np.sqrt(np.mean((y[hl] - lm[hl]) ** 2))
    pl = norm.cdf(lm / sl)
    print(f"\nVs closing line, {hl.sum()} tourney games with a line (2024-25 missing):")
    print(f"  line            ll {logloss(y[hl], pl[hl]):.4f}  rmse {np.sqrt(np.mean((y[hl]-lm[hl])**2)):.2f}")
    for k in models:
        print(f"  {k:<15} ll {logloss(y[hl], P[k][hl]):.4f}  rmse {np.sqrt(np.mean((y[hl]-MU[k][hl])**2)):.2f}")
    # bootstrap F vs C
    for part, msk in (("all", ev), ("tourney", ev & tz)):
        w = y[msk] > 0
        def l(p): p = np.clip(p[msk], 1e-4, 1 - 1e-4); return -(w * np.log(p) + (~w) * np.log(1 - p))
        for a, b in (("F full (style)", "C core"), ("C core", "K ratings+home")):
            d = l(P[a]) - l(P[b]); rng = np.random.default_rng(0)
            bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
            print(f"  [{part}] {a} - {b}: {d.mean():+.4f}  95% CI [{np.percentile(bs,2.5):+.4f}, {np.percentile(bs,97.5):+.4f}]")
    m = GameModel(use_style=True).fit(X[X["season"] <= 2026])
    c = m.coefficients()
    print("\ncore coefficients:", c[["k_margin", "r_margin", "loc", "travel", "rest", "avail"]].round(3).to_dict(), "s0", round(m.s0_, 2))
    X.assign(**{f"p_{k.split()[0]}": v for k, v in P.items()}).to_parquet(CACHE / "step2_backtest.parquet")


if __name__ == "__main__":
    main()
