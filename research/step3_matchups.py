"""Step 3 experiment: can style bring *matchup* value?  Forward-chained 2019-2026, added on top of the core model.

Families (all antisymmetric: f(A,B) - f(B,A)):
  F1 factor clashes      offense factor of A x defense factor of B (current live model)
  F2 tendency clashes    z(A off_x) * z(B def_x) for each style stat x
  F3 exec x opportunity  z(A exec_x) * z(B def_x) and 3-way z(A exec_x) * z(A off_x) * z(B def_x)
                         (+ defensive execution: z(B def_exec_x) * z(A off_x))
  F4 learned low-rank    bilinear  u(A)' v(B) - u(B)' v(A),  u = W1 z(A), v = W2 z(B), rank r, on all raw z-features
Also a mechanism check: do realized game stats show non-additive matchup interactions?
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mmkm.backtest import assemble  # noqa: E402
from mmkm.features import FEATURES  # noqa: E402
from mmkm.gamemodel import GameModel, logloss, style_terms  # noqa: E402
from mmkm.paths import DATA  # noqa: E402

CACHE = DATA / "cache"
EXEC = {"rim_rate": "rim_fg", "three_rate": "three_fg", "mid_rate": "mid_fg", "trans_rate": "trans_ppp",
        "late_clock": "late_fg", "ft_rate": "ft_pct"}
STYLE = [f for f in FEATURES if f not in ("smid_rate", "lmid_rate", "two_dist", "c3_share", "pullup_rate", "iso_rate",
                                          "drive_rate", "hook_rate", "lob_rate", "shotclock_tov")]
torch.set_num_threads(4)


def attach_raw(X: pd.DataFrame, G: pd.DataFrame) -> pd.DataFrame:
    sn = pd.concat([pd.read_parquet(f) for f in sorted((CACHE / "snaps_full").glob("snaps_*.parquet"))])
    sn["asof"] = pd.to_datetime(sn["asof"])
    raw = [c for c in sn.columns if c.startswith(("off_", "def_")) and c[4:] in set(STYLE) | set(EXEC.values()) | {"ppp"}]
    # z-score within each snapshot date (season-relative, removes era drift)
    grp = sn.groupby(["season", "asof"])[raw]
    sn[raw] = (sn[raw] - grp.transform("mean")) / grp.transform("std")
    sn = sn[["season", "asof", "team_id"] + raw].sort_values("asof")
    g = G.set_index("game_id").loc[X["game_id"]].reset_index()
    for side, col, p in (("h", "home_id", "A_"), ("a", "away_id", "B_")):
        x = g[["game_id", "season", "date", col]].rename(columns={col: "team_id"})
        x["key"] = x["date"] - pd.Timedelta(days=1)
        m = pd.merge_asof(x.sort_values("key"), sn, left_on="key", right_on="asof", by=["season", "team_id"],
                          direction="backward").set_index("game_id").reindex(X["game_id"])
        for c in raw:
            X[p + c] = m[c].to_numpy()
    return X, raw


def fam_F2(X):
    return pd.DataFrame({f"t_{x}": X[f"A_off_{x}"] * X[f"B_def_{x}"] - X[f"B_off_{x}"] * X[f"A_def_{x}"] for x in STYLE}).fillna(0)


def fam_F3(X):
    d = {}
    for x, e in EXEC.items():
        d[f"e_{e}*opp_{x}"] = X[f"A_off_{e}"] * X[f"B_def_{x}"] - X[f"B_off_{e}"] * X[f"A_def_{x}"]
        d[f"e3_{e}*{x}*opp"] = (X[f"A_off_{e}"] * X[f"A_off_{x}"] * X[f"B_def_{x}"]
                                - X[f"B_off_{e}"] * X[f"B_off_{x}"] * X[f"A_def_{x}"])
        d[f"dexec_{e}*{x}"] = X[f"A_off_{x}"] * X[f"B_def_{e}"] - X[f"B_off_{x}"] * X[f"A_def_{e}"]
    # the user's example: 3-point shooting that leans on transition vs. a get-back defense
    d["3fg*trans*opp_trans"] = (X["A_off_three_fg"] * X["A_off_trans_rate"] * X["B_def_trans_rate"]
                                - X["B_off_three_fg"] * X["B_off_trans_rate"] * X["A_def_trans_rate"])
    d["3fg*opp_trans"] = X["A_off_three_fg"] * X["B_def_trans_rate"] - X["B_off_three_fg"] * X["A_def_trans_rate"]
    return pd.DataFrame(d).fillna(0)


def ridge_fit(Z, y, alpha):
    sd = np.sqrt(np.mean(Z ** 2, 0)); sd[sd == 0] = 1
    Zs = Z / sd
    b = np.linalg.solve(Zs.T @ Zs + alpha * np.eye(Z.shape[1]), Zs.T @ y)
    return b / sd


class LowRank(torch.nn.Module):
    def __init__(self, d, r):
        super().__init__()
        self.W1 = torch.nn.Linear(d, r, bias=False)
        self.W2 = torch.nn.Linear(d, r, bias=False)
        torch.nn.init.normal_(self.W1.weight, std=0.05); torch.nn.init.normal_(self.W2.weight, std=0.05)

    def forward(self, a, b):
        return (self.W1(a) * self.W2(b)).sum(1) - (self.W1(b) * self.W2(a)).sum(1)


def fit_lowrank(ZA, ZB, res, r=3, l2=3e-3, epochs=8, seed=0):
    torch.manual_seed(seed)
    A, B, R = (torch.tensor(v, dtype=torch.float32) for v in (ZA, ZB, res))
    m = LowRank(A.shape[1], r)
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    for _ in range(epochs):
        perm = torch.randperm(len(R))
        for i in range(0, len(R), 1024):
            j = perm[i:i + 1024]
            loss = ((R[j] - m(A[j], B[j])) ** 2).mean() + l2 * (m.W1.weight.pow(2).sum() + m.W2.weight.pow(2).sum())
            opt.zero_grad(); loss.backward(); opt.step()
    return m


def main():
    X, G = assemble(max_season=2026)
    X, raw = attach_raw(X, G)
    X = X.dropna(subset=["A_off_ppp", "B_off_ppp"]).reset_index(drop=True)
    y = X["y"].to_numpy()
    w = np.sqrt(X["poss"].to_numpy() / 68)
    F1 = style_terms(X).to_numpy()
    F2, F3 = fam_F2(X), fam_F3(X)
    ZA = np.nan_to_num(X[[f"A_{c}" for c in raw]].to_numpy()).clip(-4, 4)
    ZB = np.nan_to_num(X[[f"B_{c}" for c in raw]].to_numpy()).clip(-4, 4)
    variants = {"core": None, "+F1 factor clashes": F1, "+F2 tendency clashes": F2.to_numpy(),
                "+F3 exec x opportunity": F3.to_numpy(), "+F2+F3": np.c_[F2, F3], "+F4 learned low-rank": "lr"}
    P = {k: np.full(len(X), np.nan) for k in variants}
    MU = {k: np.full(len(X), np.nan) for k in variants}
    for S in range(2019, 2027):
        tr, te = (X["season"] < S).to_numpy(), (X["season"] == S).to_numpy()
        core = GameModel(use_style=False).fit(X[tr])
        base = core.predict_mu(X)
        res = y - base
        for k, Fm in variants.items():
            if Fm is None:
                add = np.zeros(len(X))
            elif isinstance(Fm, str):
                mods = [fit_lowrank(ZA[tr], ZB[tr], res[tr], seed=s) for s in range(3)]
                with torch.no_grad():
                    add = np.mean([m(torch.tensor(ZA, dtype=torch.float32), torch.tensor(ZB, dtype=torch.float32)).numpy() for m in mods], 0)
            else:
                b = ridge_fit(Fm[tr], res[tr], alpha=3e4)
                add = Fm @ b
            mu = base + add
            s0 = np.sqrt(np.mean(((y - mu) / w)[tr] ** 2))
            MU[k][te] = mu[te]; P[k][te] = norm.cdf(mu[te] / (s0 * w[te]))
        print(S, {k: round(logloss(y[te], P[k][te]), 4) for k in variants}, flush=True)
    ev = (X["season"] >= 2019).to_numpy(); tz = X["tourney"].to_numpy()
    print(f"\n{'variant':<26}{'ALL ll':>9}{'Δ vs core [95% CI]':>28}{'TOURNEY ll':>12}{'Δ':>9}")
    rng = np.random.default_rng(0)
    def ll_vec(p, m):
        p = np.clip(p[m], 1e-4, 1 - 1e-4); wn = y[m] > 0
        return -(wn * np.log(p) + (~wn) * np.log(1 - p))
    for k in variants:
        d = ll_vec(P[k], ev) - ll_vec(P["core"], ev)
        bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(1000)]
        dt = ll_vec(P[k], ev & tz) - ll_vec(P["core"], ev & tz)
        print(f"{k:<26}{logloss(y[ev], P[k][ev]):>9.4f}   {d.mean():+.4f} [{np.percentile(bs, 2.5):+.4f},{np.percentile(bs, 97.5):+.4f}]"
              f"{logloss(y[ev & tz], P[k][ev & tz]):>12.4f}{dt.mean():>+9.4f}")
    # interpret F3 on all data
    core = GameModel(use_style=False).fit(X)
    res = y - core.predict_mu(X)
    b = ridge_fit(F3.to_numpy(), res, 3e4)
    sdv = F3.std().to_numpy()
    print("\nF3 terms (pts of margin per 1 SD):")
    print(pd.Series(b * sdv, index=F3.columns).sort_values(key=np.abs, ascending=False).round(3).head(12).to_string())
    b2 = ridge_fit(F2.to_numpy(), res, 3e4)
    print("\nF2 terms (pts per 1 SD):")
    print(pd.Series(b2 * F2.std().to_numpy(), index=F2.columns).sort_values(key=np.abs, ascending=False).round(3).head(10).to_string())
    X[["game_id"]].assign(**{f"p_{k}": v for k, v in P.items()}).to_parquet(CACHE / "step3_preds.parquet")


def mechanism():
    """Realized game stats: does an A-off x B-def interaction explain variance beyond the additive model?"""
    X, G = assemble(max_season=2026)
    X, raw = attach_raw(X, G)
    rows = []
    for s in range(2016, 2027):
        tg = pd.read_parquet(DATA / "processed" / str(s) / "team_games.parquet")
        tg["poss_b"] = tg["fga"] - tg["oreb"] + tg["tov"] + 0.44 * tg["fta"]
        tg["three_rate"] = tg["tpa"] / tg["fga"].clip(lower=1)
        tg["trans_rate"] = tg.get("p_trans_a", 0) / tg.get("p_poss", 1).clip(lower=1)
        tg["tov_rate"] = tg["tov"] / tg["poss_b"].clip(lower=40)
        tg["rim_rate"] = tg.get("p_rim_a", 0) / tg.get("p_fga", 1).clip(lower=1)
        rows.append(tg[["game_id", "team_id", "three_rate", "trans_rate", "tov_rate", "rim_rate"]])
    tg = pd.concat(rows)
    g = G.set_index("game_id")
    out = []
    for x in ("three_rate", "trans_rate", "tov_rate", "rim_rate"):
        h = tg.merge(g[["home_id"]], left_on=["game_id", "team_id"], right_on=["game_id", "home_id"])
        d = X[["game_id", "season", f"A_off_{x}", f"B_def_{x}"]].merge(h[["game_id", x]], on="game_id").dropna()
        d = d[d["season"] >= 2017]
        yv = d[x].to_numpy(); a, bdf = d[f"A_off_{x}"].to_numpy(), d[f"B_def_{x}"].to_numpy()
        tr = (d["season"] < 2022).to_numpy(); te = ~tr
        def r2(Z):
            Z1 = np.c_[np.ones(len(Z)), Z]; b = np.linalg.lstsq(Z1[tr], yv[tr], rcond=None)[0]
            e = yv[te] - Z1[te] @ b; return 1 - e.var() / yv[te].var(), b
        r_add, _ = r2(np.c_[a, bdf]); r_int, bi = r2(np.c_[a, bdf, a * bdf])
        out.append(dict(stat=x, r2_additive=round(r_add, 4), r2_with_interaction=round(r_int, 4),
                        interaction_coef=round(bi[-1], 5), additive_coefs=np.round(bi[1:3], 4).tolist()))
    print(pd.DataFrame(out).to_string(index=False))


if __name__ == "__main__":
    mechanism() if "--mechanism" in sys.argv else main()
