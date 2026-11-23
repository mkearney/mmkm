"""Label NCAA tournament games (round, region) for every season from ESPN scoreboard notes.

python scripts/label_tourney.py 2015-2026   -> data/model/ncaa_tourney_games.csv
"""
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mmkm.espn import scoreboard  # noqa: E402
from mmkm.paths import MODEL  # noqa: E402

ROUNDS = {"FIRST FOUR": 0, "1ST ROUND": 1, "2ND ROUND": 2, "SWEET 16": 3, "ELITE 8": 4, "FINAL FOUR": 5,
          "NATIONAL CHAMPIONSHIP": 6}


def label(season):
    days = [date(season, 3, 10) + timedelta(d) for d in range(35)]
    with ThreadPoolExecutor(8) as ex:
        rows = [r for res in ex.map(scoreboard, days) for r in res]
    out = []
    for r in rows:
        n = (r.get("note") or "").upper()
        if "MEN'S BASKETBALL CHAMPIONSHIP" not in n or not r.get("completed"):
            continue
        rnd = next((v for k, v in ROUNDS.items() if k in n), None)
        reg = re.search(r"- (\w+) REGION", n)
        out.append(dict(season=season, game_id=r["game_id"], date=r["date"], round=rnd,
                        region=reg.group(1).title() if reg else None, note=r["note"]))
    return out


if __name__ == "__main__":
    a, b = (sys.argv[1].split("-") + [None])[:2]
    seasons = range(int(a), int(b or a) + 1)
    rows = [r for s in seasons for r in label(s)]
    df = pd.DataFrame(rows).drop_duplicates("game_id")
    f = MODEL / "ncaa_tourney_games.csv"
    if f.exists():
        old = pd.read_csv(f, dtype={"game_id": str})
        df = pd.concat([old[~old.game_id.isin(df.game_id)], df])
    df.sort_values(["season", "date"]).to_csv(f, index=False)
    print(df.groupby("season").size().to_dict())
    print(df.groupby("round").size().to_dict())
