import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from dataclasses import asdict, replace
from scipy.optimize import minimize
from rating_eval import evaluate, G
from mmkm.ratings import RatingParams

KEYS = ["R", "q", "cap", "h", "rho0", "rho1", "rho_t", "carry_var", "init_var", "new_mean"]
base = RatingParams()
x0 = np.array([getattr(base, k) for k in KEYS])
train = lambda g: (g["season"] >= 2016) & (g["season"] <= 2022)
test = lambda g: g["season"] >= 2023
def f(x):
    p = replace(base, **{k: float(v) for k, v in zip(KEYS, x)})
    if p.R <= 10 or p.q < 0 or p.cap < 5 or not (0 <= p.rho0 <= 1) or p.carry_var < 0 or p.init_var < 1: return 9
    return evaluate(p, train)[0]["ll"]
res = minimize(f, x0, method="Nelder-Mead", options=dict(maxiter=350, xatol=1e-3, fatol=1e-6, adaptive=True))
best = replace(base, **{k: float(v) for k, v in zip(KEYS, res.x)})
print("tuned:", {k: round(v, 3) for k, v in asdict(best).items()})
for nm, p in (("default", base), ("tuned", best)):
    r = evaluate(p, test)[0]; print(nm, "TEST 2023-26", {k: round(v, 4) for k, v in r.items()})
Path(__file__).resolve().parents[1].joinpath("data/model/rating_params.json").write_text(json.dumps(asdict(best), indent=1))
