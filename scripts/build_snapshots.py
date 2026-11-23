"""Build point-in-time snapshots for seasons (parallel). python scripts/build_snapshots.py 2016-2026"""
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mmkm.pipeline import CACHE  # noqa: E402
from mmkm.snapshots import season_snapshots  # noqa: E402


FULL = "--full" in sys.argv


def run(s):
    out = CACHE / ("snaps_full" if FULL else "snaps") / f"snaps_{s}.parquet"
    if out.exists():
        return s, "cached"
    df = season_snapshots(s, full=FULL)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    return s, f"{df['asof'].nunique()} snapshots"


if __name__ == "__main__":
    a, b = (sys.argv[1].split("-") + [None])[:2]
    with Pool(4) as p:
        for s, msg in p.imap_unordered(run, range(int(a), int(b or a) + 1)):
            print(s, msg, flush=True)
