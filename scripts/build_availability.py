"""Point-in-time availability adjustments for every game. python scripts/build_availability.py 2016-2027"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mmkm.paths import DATA, MODEL  # noqa: E402
from mmkm.players import availability_adjustments, load_player_games, player_values, season_rates  # noqa: E402

OUT = DATA / "cache" / "avail"


def prior_values(s, G, beta):
    try:
        a = season_rates(load_player_games(s - 1, G[G["season"] == s - 1]))
    except FileNotFoundError:
        return None
    v = player_values(a, beta)
    return v.groupby(level=0).mean()


def run(s):
    G = pd.read_parquet(DATA / "cache" / "games_all.parquet")
    beta = np.load(MODEL / "player_beta.npy")
    f = OUT / f"avail_{s}.parquet"
    df = availability_adjustments(s, G[G["season"] == s], beta, prior_values(s, G, beta))
    df.to_parquet(f, index=False)
    return s, len(df)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    a, b = (sys.argv[1].split("-") + [None])[:2]
    with Pool(4) as p:
        for s, n in p.imap_unordered(run, range(int(a), int(b or a) + 1)):
            print(s, n, flush=True)
