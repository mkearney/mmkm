"""Barttorvik free CSVs: player-season traits (height, class, recruiting, role) + ESPN crosswalk."""
from __future__ import annotations

import difflib
import re
import time
import urllib.request

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from .paths import RAW

TDIR = RAW / "torvik"
PCOLS = {0: "name", 1: "team", 2: "conf", 3: "gp", 4: "min_pct", 5: "ortg", 6: "usg", 7: "efg", 9: "orb_pct",
         10: "drb_pct", 11: "ast_pct", 12: "to_pct", 14: "fta", 17: "twopa", 20: "tpa", 22: "blk_pct",
         23: "stl_pct", 25: "yr", 26: "ht", 32: "pid", 34: "rec_score", 37: "rim_a", 39: "mid_a", 43: "dunk_a",
         45: "pick", 50: "bpm", 51: "obpm", 52: "dbpm", 54: "mpg", 64: "role", 66: "dob"}


def download(season: int, force: bool = False):
    TDIR.mkdir(parents=True, exist_ok=True)
    for name, url in ((f"players_{season}.csv", f"https://barttorvik.com/getadvstats.php?year={season}&csv=1"),
                      (f"teams_{season}.csv", f"https://barttorvik.com/{season}_team_results.csv")):
        f = TDIR / name
        if f.exists() and not force:
            continue
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (mmkm research)"})
        with urllib.request.urlopen(req, timeout=60) as r:
            f.write_bytes(r.read())
        time.sleep(1)


def _inches(s):
    m = re.match(r"(\d+)-(\d+)", str(s))
    return int(m.group(1)) * 12 + int(m.group(2)) if m else np.nan


def players(season: int) -> pd.DataFrame:
    p = pd.read_csv(TDIR / f"players_{season}.csv", header=None, low_memory=False)
    p = p[list(PCOLS)].rename(columns=PCOLS)
    p["ht_in"] = p["ht"].map(_inches)
    p.loc[(p.ht_in < 66) | (p.ht_in > 91), "ht_in"] = np.nan
    p["class_n"] = p["yr"].map({"Fr": 1, "So": 2, "Jr": 3, "Sr": 4}).astype(float)
    p["minutes"] = p["mpg"].fillna(0) * p["gp"].fillna(0)
    p["season"] = season
    return p


def teams(season: int) -> pd.DataFrame:
    t = pd.read_csv(TDIR / f"teams_{season}.csv", index_col=False)
    return t[["team", "conf", "adjoe", "adjde", "barthag"]].assign(season=season)


def _norm(s: str) -> str:
    s = s.lower().replace("&", " and ").replace("'", "").replace(".", " ")
    s = re.sub(r"\bst\b", "state", s)
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    return " ".join(s.split())


ALIASES = {  # torvik name -> ESPN location-ish string, for names fuzzy matching gets wrong
    "Mississippi": "ole miss", "Connecticut": "uconn", "Miami FL": "miami", "Miami OH": "miami oh",
    "Louisiana Monroe": "ul monroe", "UMKC": "kansas city", "Nebraska Omaha": "omaha", "Cal St. Bakersfield":
    "cal state bakersfield", "Texas A&M Corpus Chris": "texas a and m corpus christi", "LIU Brooklyn": "long island university",
    "LIU": "long island university", "Grambling St.": "grambling", "Southeast Missouri St.": "southeast missouri state",
    "College of Charleston": "charleston", "Saint Francis": "saint francis", "St. Francis PA": "saint francis",
    "Illinois Chicago": "uic", "Tennessee Martin": "ut martin", "USC Upstate": "south carolina upstate",
    "Arkansas Pine Bluff": "arkansas pine bluff", "Gardner Webb": "gardner webb", "Southern Miss": "southern miss",
    "Penn": "pennsylvania", "UTSA": "utsa", "UTEP": "utep", "UT Rio Grande Valley": "ut rio grande valley",
    "Sam Houston St.": "sam houston", "McNeese St.": "mcneese", "Nicholls St.": "nicholls", "UMass Lowell": "umass lowell",
    "Massachusetts": "massachusetts", "Detroit": "detroit mercy", "IPFW": "purdue fort wayne", "Fort Wayne": "purdue fort wayne",
    "Purdue Fort Wayne": "purdue fort wayne", "IUPUI": "iupui", "IU Indy": "iu indianapolis", "SIU Edwardsville": "siu edwardsville",
    "Queens": "queens university", "Seattle": "seattle u", "Hawaii": "hawaii", "Saint Mary's": "saint marys",
    "Mount St. Mary's": "mount saint marys", "St. John's": "st johns", "Loyola MD": "loyola maryland",
    "Loyola Chicago": "loyola chicago", "N.C. State": "nc state", "North Carolina St.": "nc state",
    "Cal Baptist": "california baptist", "Bethune Cookman": "bethune cookman", "Texas Southern": "texas southern",
    "Prairie View A&M": "prairie view a and m", "Mississippi Valley St.": "mississippi valley state",
    "Kansas City": "kansas city", "Southeastern Louisiana": "se louisiana", "St. Thomas": "st thomas minnesota",
    "Albany": "ualbany", "FIU": "florida international", "Central Connecticut": "central connecticut",
    "Appalachian St.": "app state", "Louisiana Lafayette": "louisiana", "Texas A&M Commerce": "east texas a and m",
    "East Texas A&M": "east texas a and m", "Charleston Southern": "charleston southern", "UC San Diego": "uc san diego",
    "Southern": "southern", "Dixie St.": "utah tech", "Utah Tech": "utah tech", "Houston Baptist": "houston christian",
    "Houston Christian": "houston christian", "SIUE": "siu edwardsville", "Florida Gulf Coast": "florida gulf coast",
    "Pittsburgh": "pittsburgh", "Virginia Military Inst.": "vmi", "VMI": "vmi", "Army": "army", "Navy": "navy",
}


def espn_directory() -> pd.DataFrame:
    """Current ESPN D-I team directory (location, nickname, colors, logo). Cached in data/model."""
    from .espn import BASE, get_json
    from .paths import MODEL
    f = MODEL / "espn_teams.csv"
    if f.exists():
        return pd.read_csv(f, dtype={"team_id": str})
    js = get_json(BASE + "/teams?limit=1500")
    rows = []
    for t in js["sports"][0]["leagues"][0]["teams"]:
        t = t["team"]
        logo = (t.get("logos") or [{}])[0].get("href")
        rows.append(dict(team_id=str(t["id"]), location=t.get("location"), nickname=t.get("name"),
                         abbr=t.get("abbreviation"), short=t.get("shortDisplayName"),
                         color=t.get("color"), alt_color=t.get("alternateColor"), logo=logo))
    df = pd.DataFrame(rows)
    MODEL.mkdir(parents=True, exist_ok=True)
    df.to_csv(f, index=False)
    return df


def crosswalk(season: int, team_games: pd.DataFrame) -> pd.DataFrame:
    """Map Barttorvik team names -> ESPN team_id for one season using names + season 3PA/FTA totals."""
    tv = teams(season)
    pl = players(season)
    tv_tot = pl.groupby("team")[["tpa", "fta", "twopa"]].sum()
    tg = team_games
    es = tg.groupby("team_id").agg(name=("team_name", "first"), n=("game_id", "size"),
                                   tpa=("tpa", "sum"), fta=("fta", "sum"), fga=("fga", "sum"))
    d = espn_directory().set_index("team_id")
    es = es[es.index.isin(d.index) | (es["n"] >= 15)]
    es["twopa"] = es["fga"] - es["tpa"]
    tnames = tv["team"].tolist()
    eids = es.index.tolist()
    elocs = []
    for tid, nm in zip(eids, es["name"]):
        if tid in d.index:
            elocs.append([_norm(d.at[tid, "location"]), _norm(str(d.at[tid, "short"]))])
        else:  # historical / no longer listed: drop the nickname word(s)
            w = _norm(nm).split()
            elocs.append([" ".join(w[:-1]) or nm, " ".join(w[:-2]) or nm])
    cost = np.zeros((len(tnames), len(eids)))
    for i, t in enumerate(tnames):
        key = _norm(ALIASES.get(t, t))
        tt = tv_tot.loc[t] if t in tv_tot.index else None
        for j, cands in enumerate(elocs):
            sim = max(difflib.SequenceMatcher(None, key, c).ratio() for c in cands)
            exact = any(key == c for c in cands)
            stat = 0.0
            if tt is not None:
                e = es.iloc[j]
                rt = np.array([tt["tpa"], tt["fta"]]) / max(tt["tpa"] + tt["twopa"], 1)
                re_ = np.array([e["tpa"], e["fta"]]) / max(e["fga"], 1)
                stat = float(np.abs(rt - re_).sum())  # rate gap, ~0.0-0.3
            cost[i, j] = (0 if exact else 2 * (1 - sim)) + 0.5 * min(stat, 0.5)
    r, c = linear_sum_assignment(cost)
    out = pd.DataFrame({"torvik": [tnames[i] for i in r], "team_id": [eids[j] for j in c],
                        "espn_name": [es.iloc[j]["name"] for j in c], "cost": cost[r, c]})
    out["season"] = season
    return out
