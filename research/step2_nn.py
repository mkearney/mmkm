"""Neural challenger: antisymmetric two-tower matchup network (PyTorch), forward-chained like step2_backtest."""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "research"))
from step2_backtest import assemble  # noqa: E402
from mmkm.gamemodel import GameModel, logloss  # noqa: E402

torch.set_num_threads(4)


def team_cols(X):
    sty = sorted(c[2:] for c in X.columns if c.startswith("a_") and c[2:4] in ("of", "df", "ro"))
    return sty


def side(X, s):
    o, d = ("k_oA", "k_dA") if s == "a" else ("k_oB", "k_dB")
    po, pd_ = ("k_PoA", "k_PdA") if s == "a" else ("k_PoB", "k_PdB")
    t = "k_tA" if s == "a" else "k_tB"
    cols = [X[o] / 10, X[d] / 10, X[t] / 5, np.sqrt(X[po]) / 5, np.sqrt(X[pd_]) / 5, X[f"{s}_avail"] / 5,
            np.log1p(X[f"{'home' if s == 'a' else 'away'}_miles"].fillna(300)) / 5, X[f"{s}_rest"].fillna(7) / 7]
    cols += [X[f"{s}_{c}"].fillna(0) for c in team_cols(X)]
    return np.column_stack(cols).astype(np.float32)


class Net(nn.Module):
    def __init__(self, d, h=48, e=16, dctx=4):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Dropout(0.1), nn.Linear(h, e), nn.GELU())
        self.pair = nn.Sequential(nn.Linear(3 * e + dctx, h), nn.GELU(), nn.Dropout(0.1), nn.Linear(h, 1))
        self.lin = nn.Linear(d, 1, bias=False)
        self.hca = nn.Parameter(torch.tensor(1.5))
        self.sig = nn.Sequential(nn.Linear(2 * e + dctx - 1, 8), nn.GELU(), nn.Linear(8, 1))

    def forward(self, a, b, ctx, poss):
        ea, eb = self.enc(a), self.enc(b)
        cs = ctx.clone(); cs[:, 0] = -cs[:, 0]
        g = self.pair(torch.cat([ea, eb, ea * eb, ctx], 1)) - self.pair(torch.cat([eb, ea, ea * eb, cs], 1))
        per100 = g.squeeze(1) + self.lin(a - b).squeeze(1)
        mu = per100 * poss / 100 + self.hca * ctx[:, 0]
        sigma = (8 + F.softplus(self.sig(torch.cat([ea + eb, ea * eb, ctx[:, 1:]], 1)).squeeze(1) + 3)) * torch.sqrt(poss / 68)
        return mu, sigma


def fit_predict(Xtr, Xte, seed=0, epochs=12):
    torch.manual_seed(seed); np.random.seed(seed)
    def tens(X):
        ctx = np.column_stack([X["loc"], X["tourney"].astype(float), X["conf_game"], X["post"]]).astype(np.float32)
        return (torch.tensor(side(X, "a")), torch.tensor(side(X, "b")), torch.tensor(ctx),
                torch.tensor(X["poss"].to_numpy(np.float32)), torch.tensor(X["y"].to_numpy(np.float32)))
    A, B, C, P, Y = tens(Xtr)
    net = Net(A.shape[1]); opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3)
    n = len(Y)
    for ep in range(epochs):
        net.train(); perm = torch.randperm(n)
        for i in range(0, n, 512):
            j = perm[i:i + 512]
            # random side swap for symmetry robustness
            mu, sg = net(A[j], B[j], C[j], P[j])
            loss = (torch.log(sg) + 0.5 * ((Y[j] - mu) / sg) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        a, b, c, p, y = tens(Xte); mu, sg = net(a, b, c, p)
    return mu.numpy(), sg.numpy()


def main():
    X, _ = assemble()
    y = X["y"].to_numpy()
    PN, PF = np.full(len(X), np.nan), np.full(len(X), np.nan)
    for S in range(2019, 2027):
        tr, te = (X["season"] < S).to_numpy(), (X["season"] == S).to_numpy()
        mus, sgs = zip(*[fit_predict(X[tr], X[te], seed=k) for k in range(3)])
        mu, sg = np.mean(mus, 0), np.mean(sgs, 0)
        PN[te] = norm.cdf(mu / sg)
        mF, _, pF = GameModel(alpha_style=30000).fit(X[tr]).predict(X[te]); PF[te] = pF
        print(S, "NN", round(logloss(y[te], PN[te]), 4), "F", round(logloss(y[te], PF[te]), 4), flush=True)
    ev = (X["season"] >= 2019).to_numpy(); tz = X["tourney"].to_numpy()
    for nm, msk in (("all", ev), ("tourney", ev & tz)):
        print(f"{nm}: NN {logloss(y[msk], PN[msk]):.4f}  F {logloss(y[msk], PF[msk]):.4f}  blend {logloss(y[msk], (PN[msk]+PF[msk])/2):.4f}")


if __name__ == "__main__":
    main()
