"""Does style change the *uncertainty* of a game (sigma) rather than its expected margin?
log sigma = log(s0*sqrt(poss/68)) + gamma . v,   v = symmetric style features of the two teams. Forward-chained."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "research"))
from step3_matchups import attach_raw  # noqa: E402
from mmkm.backtest import assemble  # noqa: E402
from mmkm.gamemodel import GameModel, logloss  # noqa: E402

X, G = assemble(max_season=2026); X, raw = attach_raw(X, G)
X = X.dropna(subset=["A_off_ppp", "B_off_ppp"]).reset_index(drop=True)
y = X["y"].to_numpy(); w = np.sqrt(X["poss"].to_numpy() / 68)
V = pd.DataFrame({
    "3pa_both": X["A_off_three_rate"] + X["B_off_three_rate"],
    "3pa_allowed_both": X["A_def_three_rate"] + X["B_def_three_rate"],
    "tov_both": X["A_off_tov_rate"] + X["B_off_tov_rate"],
    "pressure_both": X["A_def_tov_rate"] + X["B_def_tov_rate"],
    "orb_both": X["A_off_orb_rate"] + X["B_off_orb_rate"],
    "trans_both": X["A_off_trans_rate"] + X["B_off_trans_rate"],
    "ft_both": X["A_off_ft_rate"] + X["B_off_ft_rate"],
    "abs_gap": np.abs(X["k_margin"]) / 10, "neutral": X["neutral"].astype(float), "tourney": X["tourney"].astype(float),
}).fillna(0).to_numpy()
cols = ["3pa_both", "3pa_allowed_both", "tov_both", "pressure_both", "orb_both", "trans_both", "ft_both", "abs_gap", "neutral", "tourney"]
P0, P1 = np.full(len(X), np.nan), np.full(len(X), np.nan)
for S in range(2019, 2027):
    tr, te = (X["season"] < S).to_numpy(), (X["season"] == S).to_numpy()
    mu = GameModel(alpha_style=30000).fit(X[tr]).predict_mu(X)
    r = (y - mu) / w
    s0 = np.sqrt(np.mean(r[tr] ** 2))
    def nll(g): ls = np.log(s0) + V[tr] @ g; return np.mean(ls + 0.5 * (r[tr] / np.exp(ls)) ** 2) + 1e-3 * g @ g
    g = minimize(nll, np.zeros(V.shape[1]), method="L-BFGS-B").x
    P0[te] = norm.cdf(mu[te] / (s0 * w[te])); P1[te] = norm.cdf(mu[te] / (s0 * np.exp(V[te] @ g) * w[te]))
    if S == 2026: gam = g
ev = (X["season"] >= 2019).to_numpy(); tz = X["tourney"].to_numpy()
for nm, m in (("all", ev), ("tourney", ev & tz)):
    pv = lambda p: (lambda q, wn: -(wn * np.log(q) + (~wn) * np.log(1 - q)))(np.clip(p[m], 1e-4, 1 - 1e-4), y[m] > 0)
    d = pv(P1) - pv(P0); rng = np.random.default_rng(0); bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(1000)]
    print(f"{nm}: constant sigma {logloss(y[m], P0[m]):.4f}  style sigma {logloss(y[m], P1[m]):.4f}  Δ {d.mean():+.4f} [{np.percentile(bs,2.5):+.4f},{np.percentile(bs,97.5):+.4f}]")
print("sigma multipliers per +1 SD (each team, last fit):", {c: round(float(np.exp(gv)), 3) for c, gv in zip(cols, gam)})
