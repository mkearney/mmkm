"""Full historical build: adjusted team-season tables for every season, then fit the style model.

python scripts/build.py            # tables (2 passes) + fit model + score all seasons
python scripts/build.py --fit-only # refit model from cached tables
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mmkm.paths import FIRST_SEASON, MODEL, PROC, current_season  # noqa: E402
from mmkm.pipeline import CACHE, build_season, estimate_persistence, load_season, priors_from  # noqa: E402

CACHE.mkdir(parents=True, exist_ok=True)
MODEL.mkdir(parents=True, exist_ok=True)


def jsonable(o):
    if isinstance(o, dict):
        return {k: jsonable(v) for k, v in o.items()}
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


def seasons_available():
    return [s for s in range(FIRST_SEASON, current_season() + 1) if (PROC / str(s) / "games.parquet").exists()]


def build_tables():
    seasons = seasons_available()
    cur = current_season()
    loaded, p1, metas = {}, {}, {}
    for s in seasons:
        t = time.time()
        loaded[s] = load_season(s)
        p1[s], metas[s], _ = build_season(s, loaded=loaded[s])
        print(f"pass1 {s}: {len(p1[s])} teams, {time.time() - t:.0f}s", flush=True)
    done = [s for s in seasons if s != cur]
    rho = estimate_persistence({s: p1[s] for s in done})
    (MODEL / "persistence.json").write_text(json.dumps(rho, indent=1))
    final, fmeta = {}, {}
    for s in seasons:
        t = time.time()
        pri = None
        if s - 1 in final:
            teams = sorted(set(loaded[s][1]["team_id"]))
            pri = priors_from(final[s - 1], teams, rho, fmeta[s - 1])
        final[s], fmeta[s], _ = build_season(s, priors=pri, loaded=loaded[s])
        final[s].to_parquet(CACHE / f"team_season_{s}.parquet", index=False)
        (CACHE / f"meta_{s}.json").write_text(json.dumps(jsonable(fmeta[s])))
        print(f"pass2 {s}: {time.time() - t:.0f}s  coverage={fmeta[s]['_coverage']}", flush=True)
    # last completed season is the prior for the live season's daily refresh
    last = max(done)
    final[last].to_parquet(MODEL / f"team_season_{last}.parquet", index=False)
    (MODEL / f"meta_{last}.json").write_text(json.dumps(jsonable(fmeta[last])))


if __name__ == "__main__":
    if "--fit-only" not in sys.argv:
        build_tables()
