"""Fit the final game model on all completed seasons + run the forward-chained backtest (for the Method page).

python scripts/train.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mmkm.backtest import assemble, backtest, train_final  # noqa: E402
from mmkm.paths import MODEL, current_season  # noqa: E402

if __name__ == "__main__":
    X, _ = assemble(max_season=current_season() - 1)
    res = backtest(X)
    (MODEL / "backtest.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res["models"], indent=1))
    m = train_final(X)
    c = m.coefficients()
    print("core:", c[["k_margin", "r_margin", "loc", "travel", "rest", "avail"]].round(3).to_dict())
