"""Incrementally ingest ESPN games for one or more seasons.

python scripts/ingest.py 2026            # one season
python scripts/ingest.py 2015-2027       # range
python scripts/ingest.py current         # current season, new games only (daily refresh)
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mmkm.espn import BASE, get_json, parse_summary, scoreboard, season_dates  # noqa: E402
from mmkm.paths import PROC, RAW, current_season  # noqa: E402

TABLES = ("games", "team_games", "player_games", "lineups")


def load_schedule(season: int, refresh_recent: bool) -> pd.DataFrame:
    f = RAW / f"schedule_{season}.parquet"
    today = date.today()
    old = pd.read_parquet(f) if f.exists() else pd.DataFrame(columns=["game_id", "date", "completed", "season_type"])
    have_days = set(old["date"]) if len(old) else set()
    days = []
    for d in season_dates(season, end=today):
        iso = d.isoformat()
        recent = (today - d) <= timedelta(days=3)
        if iso not in have_days or (refresh_recent and recent):
            days.append(d)
    rows = []
    with ThreadPoolExecutor(8) as ex:
        for res in ex.map(scoreboard, days):
            rows += res
    new = pd.DataFrame(rows)
    if len(new):
        old = old[~old["date"].isin(set(new["date"]))] if len(old) else old
        # mark days with no games so we don't re-query them
        empty = sorted({d.isoformat() for d in days} - set(new["date"]))
    else:
        empty = [d.isoformat() for d in days]
    filler = pd.DataFrame({"game_id": [None] * len(empty), "date": empty, "completed": False, "season_type": None})
    sched = pd.concat([x for x in (old, new, filler) if len(x)], ignore_index=True)
    # never cache "no games" for today/future: they may be filled later
    sched = sched[~(sched["game_id"].isna() & (pd.to_datetime(sched["date"]).dt.date >= today - timedelta(days=1)))]
    RAW.mkdir(parents=True, exist_ok=True)
    sched.to_parquet(f, index=False)
    return sched[sched["game_id"].notna()].drop_duplicates("game_id")


def fetch_parse(gid: str, season: int):
    js = get_json(f"{BASE}/summary?event={gid}")
    if not js:
        return None
    try:
        return parse_summary(js, season)
    except Exception as e:  # keep crawling; log
        print(f"  parse error {gid}: {e!r}", flush=True)
        return None


def ingest_season(season: int, workers: int = 12, refresh_recent: bool = False):
    t0 = time.time()
    sched = load_schedule(season, refresh_recent)
    sched = sched[sched["completed"].astype(bool)]
    out = PROC / str(season)
    out.mkdir(parents=True, exist_ok=True)
    existing = {t: pd.read_parquet(out / f"{t}.parquet") if (out / f"{t}.parquet").exists() else None for t in TABLES}
    done = set(existing["games"]["game_id"]) if existing["games"] is not None else set()
    todo = [g for g in sched["game_id"] if g not in done]
    print(f"[{season}] schedule {len(sched)} completed games, {len(todo)} to fetch", flush=True)
    acc = {t: [] for t in TABLES}
    n = 0

    def flush():
        for i, t in enumerate(TABLES):
            if not acc[t]:
                continue
            df = pd.DataFrame(acc[t])
            if existing[t] is not None:
                df = pd.concat([existing[t], df], ignore_index=True)
            df.to_parquet(out / f"{t}.parquet", index=False)
            existing[t] = df
            acc[t] = []

    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(fetch_parse, g, season): g for g in todo}
        for fu in as_completed(futs):
            r = fu.result()
            if r is None:
                continue
            g, tg, pg, lu = r
            acc["games"].append(g)
            acc["team_games"] += tg
            acc["player_games"] += pg
            acc["lineups"] += lu
            n += 1
            if n % 1000 == 0:
                flush()
                print(f"  [{season}] {n}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)
    flush()
    print(f"[{season}] done: {n} new games in {time.time() - t0:.0f}s", flush=True)


def parse_seasons(arg: str):
    if arg == "current":
        return [current_season()]
    if "-" in arg:
        a, b = arg.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(arg)]


if __name__ == "__main__":
    seasons = parse_seasons(sys.argv[1] if len(sys.argv) > 1 else "current")
    for s in seasons:
        ingest_season(s, refresh_recent=(s == current_season()))
