from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"          # schedules (not committed)
PROC = DATA / "processed"   # parsed per-season tables
MODEL = DATA / "model"      # fitted style model artifacts (committed)
SITE = ROOT / "docs"   # served by GitHub Pages (main branch, /docs)
SITE_DATA = SITE / "data"

FIRST_SEASON = 2015  # shot coordinates + consistent PBP


def current_season(today: date | None = None) -> int:
    d = today or date.today()
    return d.year + 1 if d.month >= 8 else d.year
