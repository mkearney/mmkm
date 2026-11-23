import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from scipy.stats import norm
from mmkm.ratings import RatingEngine, RatingParams

G = pd.read_parquet(Path(__file__).resolve().parents[1] / "data/cache/games_all.parquet")
C = pd.read_parquet(Path(__file__).resolve().parents[1] / "data/cache/continuity.parquet"); C["transfer_in"] = C["transfer_in"].clip(0, 1)
G = G[G["season"] <= 2026].reset_index(drop=True)
Y = (G["home_score"] - G["away_score"]).to_numpy(float)

def evaluate(p, mask_fn=lambda g: g["season"] >= 2016, sigma=None):
    eng = RatingEngine(p); pre = eng.run(G, C)
    m, poss = RatingEngine.pre_margin(pre, G, p.h)
    m = m.to_numpy(); mk = mask_fn(G).to_numpy()
    resid = Y[mk] - m[mk]
    sig = sigma or resid.std()
    pr = np.clip(norm.cdf(m / sig), 1e-4, 1 - 1e-4); w = Y > 0
    ll = -(w * np.log(pr) + (~w) * np.log(1 - pr))
    slope = np.polyfit(m[mk], Y[mk], 1)[0]
    return dict(rmse=float(np.sqrt(np.mean(resid ** 2))), ll=float(ll[mk].mean()), slope=float(slope),
                ll_t=float(ll[mk & G["tourney"].to_numpy()].mean()), ll_1926=float(ll[(G['season']>=2019).to_numpy()].mean()),
                ll_t1926=float(ll[(G['season']>=2019).to_numpy() & G["tourney"].to_numpy()].mean())), pre, m

if __name__ == "__main__":
    t = time.time(); r, pre, m = evaluate(RatingParams()); print(r, f"{time.time()-t:.1f}s")
