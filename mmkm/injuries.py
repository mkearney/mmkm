"""Live injury / availability information -> P(player plays).

Sources, later ones win:
  1. Heuristic: a rotation player who missed his team's last 2 games is probably out (applied in live.py).
  2. Covers.com NCAAB injury page and Rotowire's public injury-report JSON (approach borrowed from mmai).
  3. overrides/injuries.yaml (hand-maintained).
"""
from __future__ import annotations

import datetime as dt
import json
import re
import unicodedata
import urllib.request

import pandas as pd
import yaml

from .paths import RAW, ROOT

OVERRIDES = ROOT / "overrides" / "injuries.yaml"
ROTOWIRE = "https://www.rotowire.com/cbasketball/tables/injury-report.php?team=ALL&pos=ALL"
COVERS = "https://www.covers.com/sport/basketball/ncaab/injuries"
STATUS = {"out": 0.0, "out for season": 0.0, "out indefinitely": 0.0, "suspended": 0.0, "doubtful": 0.15,
          "game time decision": 0.5, "questionable": 0.5, "day-to-day": 0.6, "probable": 0.9, "available": 1.0}
COLS = ["player", "team", "status", "injury", "source"]


def norm_name(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[.'\-]", " ", s)
    s = re.sub(r"\b(jr|sr|ii|iii|iv)\b", "", s)
    return " ".join(s.split())


def _get(url: str, timeout=40) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (mmkm research)"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def rotowire() -> pd.DataFrame:
    try:
        data = json.loads(_get(ROTOWIRE))
        df = pd.DataFrame(data)
        if df.empty:
            return pd.DataFrame(columns=COLS)
        return df.assign(source="rotowire")[["player", "team", "status", "injury", "source"]]
    except Exception as e:  # noqa: BLE001
        print("rotowire unavailable:", e)
        return pd.DataFrame(columns=COLS)


def covers() -> pd.DataFrame:
    from bs4 import BeautifulSoup
    try:
        soup = BeautifulSoup(_get(COVERS), "lxml")
    except Exception as e:  # noqa: BLE001
        print("covers unavailable:", e)
        return pd.DataFrame(columns=COLS)
    rows = []
    for cnt in soup.select("td.covers-CoversSeasonInjuries-injuryCountColumn"):
        if cnt.get_text(strip=True) in ("(0)", ""):
            continue
        hdr = cnt.find_parent("table")
        el = hdr.select_one(".covers-CoversMatchups-teamName a") if hdr else None
        body = hdr.find_next("table") if hdr else None
        if el is None or body is None:
            continue
        team = el.get_text(" ", strip=True)
        for tr in body.select("tbody tr"):
            tds, link = tr.find_all("td"), tr.select_one("a.player-link")
            if link is None or len(tds) < 3:
                continue
            slug = link.get("href", "").rstrip("/").split("/")[-1]
            player = " ".join(w.capitalize() for w in slug.split("-") if not w.isdigit()) or link.get_text(" ", strip=True)
            b = tds[2].find("b")
            st = (b or tds[2]).get_text(" ", strip=True)
            status, _, injury = st.partition(" - ")
            rows.append(dict(player=player, team=team, status=status.strip(), injury=injury.strip(), source="covers"))
    return pd.DataFrame(rows, columns=COLS)


def manual() -> pd.DataFrame:
    if not OVERRIDES.exists():
        return pd.DataFrame(columns=COLS + ["avail"])
    items = (yaml.safe_load(OVERRIDES.read_text()) or {}).get("injuries") or []
    rows = []
    for it in items:
        if it.get("until") and pd.Timestamp(it["until"]).date() < dt.date.today():
            continue
        rows.append(dict(player=it["player"], team=it["team"], status=it.get("status", "out"),
                         injury=it.get("note", ""), source="manual", avail=it.get("availability")))
    return pd.DataFrame(rows, columns=COLS + ["avail"])


def team_key(s: str) -> str:
    s = norm_name(s).replace("&", "and")
    s = re.sub(r"\bstate\b", "st", s)
    s = re.sub(r"\bsaint\b", "st", s)
    return s


def report(directory: pd.DataFrame, roster: pd.DataFrame) -> pd.DataFrame:
    """Match feed rows to ESPN team ids and athlete ids. roster: team_id, athlete_id, name."""
    keys = {}
    for r in directory.itertuples():
        for v in (f"{r.location} {r.nickname}", r.location, r.short, r.abbr):
            if isinstance(v, str) and v:
                keys.setdefault(team_key(v), r.team_id)
    ro = roster.assign(nk=roster["name"].map(norm_name))
    by_name = {(t, n): a for t, n, a in zip(ro["team_id"], ro["nk"], ro["athlete_id"])}
    ro["last"] = ro["nk"].str.split().str[-1]
    lc = ro.groupby(["team_id", "last"])["athlete_id"].agg(list)
    by_last = {k: v[0] for k, v in lc.items() if len(v) == 1}
    frames = [covers(), rotowire(), manual()]
    (RAW / "injuries").mkdir(parents=True, exist_ok=True)
    out = []
    for df in frames:
        for r in df.itertuples():
            tid = keys.get(team_key(r.team))
            if tid is None:
                continue
            nk = norm_name(r.player)
            aid = by_name.get((tid, nk)) or (by_last.get((tid, nk.split()[-1])) if nk else None)
            st = str(r.status).strip().lower()
            a = getattr(r, "avail", None)
            a = float(a) if a is not None and pd.notna(a) else STATUS.get(st, 0.5 if "question" in st else 0.0)
            out.append(dict(team_id=tid, athlete_id=aid, player=r.player, status=r.status, injury=r.injury,
                            source=r.source, avail=a))
    rep = pd.DataFrame(out, columns=["team_id", "athlete_id", "player", "status", "injury", "source", "avail"])
    rep.to_csv(RAW / "injuries" / f"report_{dt.date.today():%Y%m%d}.csv", index=False)
    return rep
