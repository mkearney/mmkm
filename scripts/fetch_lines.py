"""Benchmark only: closing/consensus spreads for NCAA tournament games from ESPN summaries (pickcenter)."""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mmkm.espn import BASE, get_json  # noqa: E402
from mmkm.paths import MODEL  # noqa: E402


def line(gid):
    js = get_json(f"{BASE}/summary?event={gid}") or {}
    for pc in js.get("pickcenter") or []:
        sp = pc.get("spread")
        if sp is None:
            continue
        try:
            sp = float(sp)
        except (TypeError, ValueError):
            continue
        home_fav = bool((pc.get("homeTeamOdds") or {}).get("favorite"))
        # ESPN 'spread' is the line on the home team: negative = home favored
        home_line = -abs(sp) if home_fav else abs(sp)
        return dict(game_id=gid, provider=(pc.get("provider") or {}).get("name"), home_line=home_line)
    return dict(game_id=gid, provider=None, home_line=None)


if __name__ == "__main__":
    tz = pd.read_csv(MODEL / "ncaa_tourney_games.csv", dtype={"game_id": str})
    with ThreadPoolExecutor(8) as ex:
        rows = list(ex.map(line, tz["game_id"]))
    df = tz[["season", "game_id"]].merge(pd.DataFrame(rows), on="game_id")
    df.to_csv(MODEL / "ncaa_tourney_lines.csv", index=False)
    print(df.groupby("season")["home_line"].apply(lambda s: s.notna().mean()).round(2).to_dict())
