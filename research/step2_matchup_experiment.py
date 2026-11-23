"""Step 2 experiment: does style x style improve game predictions beyond team quality?

Leak-free: each game uses the latest team snapshot dated strictly BEFORE the game.
Forward-chaining backtest: train on seasons < S, test on S (S = 2019..2026).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mmkm.paths import MODEL, PROC  # noqa: E402
from mmkm.pipeline import CACHE  # noqa: E402

SEASONS = range(2016, 2027)


def load_games():
    tz = pd.read_csv(MODEL / "ncaa_tourney_games.csv", dtype={"game_id": str})
    rows = []
    for s in SEASONS:
        g = pd.read_parquet(PROC / str(s) / "games.parquet")
        g = g[g["home_score"] + g["away_score"] > 0]
        g["season"] = s
        rows.append(g[["game_id", "season", "date", "home_id", "away_id", "home_score", "away_score", "neutral"]])
    g = pd.concat(rows, ignore_index=True)
    g["date"] = pd.to_datetime(g["date"])
    g["tourney"] = g["game_id"].isin(tz["game_id"])
    g = g.merge(tz[["game_id", "round"]], on="game_id", how="left")
    return g


def attach(g: pd.DataFrame, snaps: pd.DataFrame) -> pd.DataFrame:
    """For each game, take each team's latest snapshot with asof < game date (merge_asof)."""
    snaps = snaps.sort_values("asof")
    out = []
    for side in ("home", "away"):
        x = g[["game_id", "season", "date", f"{side}_id"]].rename(columns={f"{side}_id": "team_id"})
        x = x.sort_values("date")
        x["key_date"] = x["date"] - pd.Timedelta(days=1)  # snapshot must be before game day
        m = pd.merge_asof(x, snaps, left_on="key_date", right_on="asof", by=["season", "team_id"],
                          direction="backward")
        m = m.drop(columns=["date", "key_date", "season"]).set_index("game_id")
        out.append(m.add_prefix("a_" if side == "home" else "b_"))
    G = g.set_index("game_id").join(out[0]).join(out[1])
    return G.dropna(subset=["a_adj_em", "b_adj_em"]).reset_index()


def features(G: pd.DataFrame):
    of = sorted(c[2:] for c in G.columns if c.startswith("a_of") and not c.endswith("_sd"))
    df = sorted(c[2:] for c in G.columns if c.startswith("a_df") and not c.endswith("_sd"))
    ro = sorted(c[2:] for c in G.columns if c.startswith("a_ro") and not c.endswith("_sd"))
    poss = (G["a_tempo"] + G["b_tempo"]) / 2
    base = pd.DataFrame({
        "q": (G["a_adj_em"] - G["b_adj_em"]) * poss / 100,       # quality-implied margin
        "home": np.where(G["neutral"], 0.0, 1.0),               # A is the home team when not neutral
    })
    style = {}
    for o in of:
        for d in df:
            # A's offense x B's defense minus B's offense x A's defense (antisymmetric => margin)
            style[f"{o}x{d}"] = G[f"a_{o}"] * G[f"b_{d}"] - G[f"b_{o}"] * G[f"a_{d}"]
    for i, r1 in enumerate(ro):
        for r2 in ro[i:]:
            style[f"{r1}x{r2}"] = G[f"a_{r1}"] * G[f"b_{r2}"] - G[f"b_{r1}"] * G[f"a_{r2}"]
    for c in of + df + ro:
        style[f"d_{c}"] = G[f"a_{c}"] - G[f"b_{c}"]
    S = pd.DataFrame(style)
    return base, S, poss


def metrics(y, mu, sigma):
    p = norm.cdf(mu / sigma)
    win = (y > 0).astype(float)
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return dict(n=len(y), rmse=float(np.sqrt(np.mean((y - mu) ** 2))),
                logloss=float(-np.mean(win * np.log(p) + (1 - win) * np.log(1 - p))),
                brier=float(np.mean((p - win) ** 2)), acc=float(np.mean((p > 0.5) == (win == 1))))


def main():
    snaps = pd.concat([pd.read_parquet(f) for f in sorted((CACHE / "snaps").glob("snaps_*.parquet"))])
    snaps["asof"] = pd.to_datetime(snaps["asof"])
    G = attach(load_games(), snaps)
    y = (G["home_score"] - G["away_score"]).to_numpy(float)
    base, S, poss = features(G)
    print(f"{len(G)} games with pre-game snapshots; {int(G['tourney'].sum())} NCAA tournament games\n")
    res = {k: {"all": [], "tourney": []} for k in ("M0 quality", "M1 +style (ridge)", "M2 +style (GBM)")}
    preds = {k: np.full(len(G), np.nan) for k in res}
    sig = {}
    for s in range(2019, 2027):
        tr, te = (G["season"] < s).to_numpy(), (G["season"] == s).to_numpy()
        if te.sum() == 0:
            continue
        # M0
        X0 = base.to_numpy()
        m0 = RidgeCV(alphas=[1e-3]).fit(X0[tr], y[tr])
        r0 = y[tr] - m0.predict(X0[tr])
        preds["M0 quality"][te] = m0.predict(X0[te]); sig[("M0 quality", s)] = r0.std()
        # M1: ridge on base + style (base unpenalized-ish via scaling)
        X1 = np.c_[base.to_numpy() * 10, S.to_numpy()]
        m1 = RidgeCV(alphas=np.logspace(0, 5, 11)).fit(X1[tr], y[tr])
        preds["M1 +style (ridge)"][te] = m1.predict(X1[te]); sig[("M1 +style (ridge)", s)] = (y[tr] - m1.predict(X1[tr])).std()
        # M2: GBM on residual of M0 using raw team style vectors (both sides) -> nonlinear interactions
        raw_cols = [c for c in G.columns if (c.startswith(("a_of", "a_df", "a_ro", "b_of", "b_df", "b_ro")) and not c.endswith("_sd"))]
        X2 = np.c_[G[raw_cols].to_numpy(), base.to_numpy()]
        gb = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                           min_samples_leaf=200, l2_regularization=1.0, random_state=0)
        gb.fit(X2[tr], r0)
        preds["M2 +style (GBM)"][te] = m0.predict(X0[te]) + gb.predict(X2[te])
        sig[("M2 +style (GBM)", s)] = (r0 - gb.predict(X2[tr])).std()
        for k in res:
            for part, mask in (("all", te), ("tourney", te & G["tourney"].to_numpy())):
                if mask.sum():
                    res[k][part].append(dict(season=s, **metrics(y[mask], preds[k][mask], sig[(k, s)])))
    for part in ("all", "tourney"):
        print(f"=== {part.upper()} games, forward-chained 2019-2026 ===")
        for k in res:
            d = pd.DataFrame(res[k][part])
            w = d["n"] / d["n"].sum()
            print(f"  {k:<20} n={int(d['n'].sum()):>6}  RMSE {np.sum(w * d['rmse']):.2f}  "
                  f"logloss {np.sum(w * d['logloss']):.4f}  Brier {np.sum(w * d['brier']):.4f}  acc {np.sum(w * d['acc']):.3f}")
    # paired bootstrap on tourney log loss: M1 vs M0
    te = (G["season"] >= 2019).to_numpy()
    for part, mask in (("all", te), ("tourney", te & G["tourney"].to_numpy())):
        win = (y[mask] > 0)
        ll = {}
        for k in res:
            ssd = np.array([sig[(k, s)] for s in G["season"].to_numpy()[mask]])
            p = np.clip(norm.cdf(preds[k][mask] / ssd), 1e-4, 1 - 1e-4)
            ll[k] = -(win * np.log(p) + (~win) * np.log(1 - p))
        rng = np.random.default_rng(0)
        for k in ("M1 +style (ridge)", "M2 +style (GBM)"):
            dlt = ll[k] - ll["M0 quality"]
            bs = [dlt[rng.integers(0, len(dlt), len(dlt))].mean() for _ in range(2000)]
            print(f"  [{part}] {k} - M0 logloss: {dlt.mean():+.4f}  95% CI [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]")
    # which interactions matter (full-data ridge fit, standardized)
    Xs = S.to_numpy()
    sd = Xs.std(0)
    sd[sd == 0] = 1
    Xs = np.nan_to_num(Xs)
    m = RidgeCV(alphas=np.logspace(0, 5, 11)).fit(np.c_[base.to_numpy() * 10, Xs / sd], y)
    coef = pd.Series(m.coef_[2:], index=S.columns).sort_values(key=np.abs, ascending=False)
    print("\nTop style terms (pts of margin per 1 SD of interaction, full data):")
    print(coef.head(15).round(3).to_string())
    G.assign(y=y, **{f"pred_{k.split()[0]}": v for k, v in preds.items()}).to_parquet(CACHE / "step2_games.parquet")


if __name__ == "__main__":
    main()
