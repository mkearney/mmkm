"""Fit the style model on historical tables and publish site JSON for every season.

python scripts/publish.py --fit     # refit model (data/model/style_model.json), then publish
python scripts/publish.py           # publish with the existing model
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mmkm.cards import archetype_profiles, build_cards, model_dict  # noqa: E402
from mmkm.paths import MODEL, SITE_DATA, current_season  # noqa: E402
from mmkm.pipeline import CACHE  # noqa: E402
from mmkm.style import StyleModel  # noqa: E402
from mmkm.torvik import espn_directory  # noqa: E402

METHOD = (Path(__file__).resolve().parents[1] / "docs" / "method.html")


def load_tables():
    tabs, metas = {}, {}
    for f in sorted(CACHE.glob("team_season_*.parquet")):
        s = int(f.stem.split("_")[-1])
        tabs[s] = pd.read_parquet(f)
        metas[s] = json.loads((CACHE / f"meta_{s}.json").read_text())
    return tabs, metas


def full_coverage(meta):
    c = meta["_coverage"]
    return c["descriptors"] and c["distance"] and c["coords"] and c["pbp_share"] > 0.7


def fit(tabs, metas):
    cur = current_season()
    # all completed seasons with usable PBP; features missing in some seasons (2026+ shot detail) drop out of the
    # factor model automatically and are used only in cards / matchups until enough seasons exist
    train = [s for s in tabs if s != cur and metas[s]["_coverage"]["pbp_share"] > 0.7]
    hist = pd.concat([tabs[s] for s in train], ignore_index=True)
    hist = hist[hist["games"] >= 15].reset_index(drop=True)
    model = StyleModel().fit(hist)
    model.save(MODEL / "style_model.json")
    hist.to_parquet(MODEL / "train_table.parquet", index=False)
    print("trained on", train, len(hist), "team-seasons;",
          {b: s["k"] for b, s in model.spec["blocks"].items()})
    return model


def season_json(s, df, model, names, profiles, pcols, directory, meta, recent_df=None):
    tr = model.transform(df)
    rtr = model.transform(recent_df) if recent_df is not None else None
    cards = build_cards(df, tr, model, names, profiles, pcols, directory, recent_tr=rtr, coverage=meta["_coverage"])
    out = dict(season=s, asof=df["asof"].dropna().max(), coverage=meta["_coverage"], teams=cards)
    SITE_DATA.mkdir(parents=True, exist_ok=True)
    (SITE_DATA / f"season_{s}.json").write_text(json.dumps(sanitize(out), separators=(",", ":"), allow_nan=False, default=_clean))
    return out


def _clean(o):
    if isinstance(o, (np.floating, np.integer)):
        return None if not np.isfinite(o) else o.item()
    raise TypeError(type(o))


def sanitize(x):
    if isinstance(x, (np.floating, np.integer)):
        x = x.item()
    if isinstance(x, dict):
        return {k: sanitize(v) for k, v in x.items()}
    if isinstance(x, list):
        return [sanitize(v) for v in x]
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def publish(model, tabs, metas, recent=None, only=None):
    from mmkm.cards import load_names
    names = load_names()
    hist = pd.read_parquet(MODEL / "train_table.parquet")
    profiles, pcols = archetype_profiles(model, hist, model.transform(hist))
    directory = espn_directory()
    md = model_dict(model, names, profiles, pcols, METHOD.read_text() if METHOD.exists() else "")
    md["profiles_cols"] = None
    SITE_DATA.mkdir(parents=True, exist_ok=True)
    (SITE_DATA / "model.json").write_text(json.dumps(sanitize(md), separators=(",", ":")))
    for s, df in sorted(tabs.items()):
        if only and s not in only:
            continue
        df = df[df["games"] >= 1].reset_index(drop=True)
        rec = recent.reset_index(drop=True) if (recent is not None and s == current_season()) else None
        if rec is not None:
            rec = rec.set_index("team_id").reindex(df["team_id"]).reset_index()
        out = season_json(s, df, model, names, profiles, pcols, directory, metas[s], rec)
        print(f"published {s}: {len(out['teams'])} teams")
    seasons = sorted(int(f.stem.split("_")[1]) for f in SITE_DATA.glob("season_*.json"))
    (SITE_DATA / "index.json").write_text(json.dumps(dict(seasons=seasons, current=max(seasons))))


if __name__ == "__main__":
    tabs, metas = load_tables()
    model = fit(tabs, metas) if "--fit" in sys.argv else StyleModel.load(MODEL / "style_model.json")
    if "--no-publish" not in sys.argv:
        publish(model, tabs, metas)
