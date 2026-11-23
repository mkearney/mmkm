"""NCAA bracket (2027: 76 teams, 12 Opening Round games): projected or actual field, exact advancement
probabilities with venue-specific travel, most-likely and pool-optimal picks.
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import yaml

from .espn import BASE, get_json
from .geo import MANUAL, _norm, gazetteer
from .live import pair_frame, predict
from .paths import ROOT

SEED_ORDER = [1, 16, 8, 9, 5, 12, 4, 13, 6, 11, 3, 14, 7, 10, 2, 15]
PODS = [(1, 16, 8, 9), (5, 12, 4, 13), (6, 11, 3, 14), (7, 10, 2, 15)]
ROUND_NAMES = ["Opening Round", "Round of 64", "Round of 32", "Sweet 16", "Elite 8", "Final Four", "Championship"]
POINTS = [0, 1, 2, 4, 8, 16, 32]   # standard pool scoring by round won


def config(season: int) -> dict:
    f = ROOT / "overrides" / f"bracket_{season}.yaml"
    return yaml.safe_load(f.read_text()) if f.exists() else {}


def site_ll(s: str):
    if not s:
        return (np.nan, np.nan, s)
    city, state = [x.strip() for x in s.split(",")]
    gz = gazetteer()
    k = (_norm(city), state.lower())
    ll = MANUAL.get(k) or gz.get(k) or (np.nan, np.nan)
    return (ll[0], ll[1], s)


# ------------------------------------------------------------------ field
def projected_field(T: pd.DataFrame, info: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Auto bid = top Power team per conference; at-large by Power; S-curve seeding."""
    n = cfg.get("field_size", 76)
    n_oa, n_ol = cfg.get("opening_auto", 12), cfg.get("opening_at_large", 12)
    t = info[["team_id", "conf", "power"]].dropna(subset=["conf"]).sort_values("power", ascending=False)
    auto = t.groupby("conf").head(1).assign(bid="auto")
    rest = t[~t["team_id"].isin(auto["team_id"])].head(n - len(auto)).assign(bid="at-large")
    f = pd.concat([auto, rest]).sort_values("power", ascending=False).reset_index(drop=True)
    f["opening"] = False
    low_auto = f[f["bid"] == "auto"].tail(n_oa).index
    low_al = f[f["bid"] == "at-large"].tail(n_ol).index
    f.loc[low_auto, "opening"] = True
    f.loc[low_al, "opening"] = True
    # 64 entries: direct teams + opening games (paired by adjacent strength within each group)
    entries = [dict(teams=[r.team_id], strength=r.power) for r in f[~f["opening"]].itertuples()]
    for grp in (low_al, low_auto):
        g = f.loc[grp].sort_values("power", ascending=False)
        ids = g["team_id"].tolist()
        for i in range(0, len(ids), 2):
            pair = ids[i:i + 2]
            entries.append(dict(teams=pair, strength=g.set_index("team_id").loc[pair, "power"].mean()))
    E = pd.DataFrame(entries).sort_values("strength", ascending=False).reset_index(drop=True).head(64)
    E["seed"] = E.index // 4 + 1
    regions = [r["name"] for r in cfg.get("regions", [{"name": n} for n in ("South", "West", "Midwest", "East")])]
    E["region"] = [regions[(i % 4) if (i // 4) % 2 == 0 else 3 - (i % 4)] for i in range(len(E))]
    return E


def actual_field(season: int, cfg: dict) -> pd.DataFrame | None:
    """Read the announced bracket from ESPN scoreboard notes (Opening Round + Round of 64 games)."""
    rows = []
    for d in range(30):
        day = date(season, 3, 12) + timedelta(days=d)
        js = get_json(f"{BASE}/scoreboard?dates={day:%Y%m%d}&groups=50&limit=500") or {}
        for e in js.get("events", []):
            c = e["competitions"][0]
            note = ((c.get("notes") or [{}])[0].get("headline") or "").upper()
            if "MEN'S BASKETBALL CHAMPIONSHIP" not in note:
                continue
            rnd = 0 if ("FIRST FOUR" in note or "OPENING" in note) else 1 if "1ST ROUND" in note else None
            if rnd is None:
                continue
            reg = note.split(" REGION")[0].split("- ")[-1].title() if "REGION" in note else None
            for t in c["competitors"]:
                rows.append(dict(round=rnd, region=reg, game=e["id"], team_id=t["team"]["id"],
                                 seed=(t.get("curatedRank") or {}).get("current")))
    if not rows:
        return None
    R = pd.DataFrame(rows)
    entries = []
    for (reg, seed), g in R[R["round"] == 0].groupby(["region", "seed"]):
        entries.append(dict(teams=g["team_id"].tolist(), seed=int(seed), region=reg))
    opening = {t for e in entries for t in e["teams"]}
    for r in R[(R["round"] == 1) & ~R["team_id"].isin(opening)].itertuples():
        if r.seed and r.seed <= 16:
            entries.append(dict(teams=[r.team_id], seed=int(r.seed), region=r.region))
    E = pd.DataFrame(entries).drop_duplicates(subset=["region", "seed"], keep="first")
    return E if len(E) == 64 else None


# ------------------------------------------------------------------ probabilities
class Bracket:
    def __init__(self, T, models, E: pd.DataFrame, cfg: dict, projected: bool):
        self.T, self.M, self.E, self.cfg, self.projected = T, models, E, cfg, projected
        self._cache = {}

    def pwin(self, A: list, B: list, site):
        """Matrix of P(A_i beats B_j) at a neutral site."""
        key = (tuple(A), tuple(B), site[2])
        if key in self._cache:
            return self._cache[key]
        AA = np.repeat(A, len(B)); BB = np.tile(B, len(A))
        X = pair_frame(self.T, AA, BB, np.zeros(len(AA)), np.full(len(AA), site[0]), np.full(len(AA), site[1]))
        _, _, p, _ = predict(self.M, X)
        P = p.reshape(len(A), len(B))
        self._cache[key] = P
        return P

    def play(self, left: dict, right: dict, site) -> dict:
        a, b = list(left), list(right)
        P = self.pwin(a, b, site)
        pa = np.array([left[x] for x in a]); pb = np.array([right[x] for x in b])
        win_a = pa * (P @ pb)
        win_b = pb * ((1 - P).T @ pa)
        return {**dict(zip(a, win_a)), **dict(zip(b, win_b))}

    def run(self):
        cfg = self.cfg
        regions = [r["name"] for r in cfg["regions"]]
        reg_site = {r["name"]: site_ll(r.get("site")) for r in cfg["regions"]}
        fr_sites = [site_ll(s) for s in cfg.get("first_round_sites", [])]
        op_site = site_ll((cfg.get("opening_sites") or [None])[0])
        ff_site = site_ll(cfg.get("final_four_site"))
        reach = {}   # team -> list of P(win round r) r=0..6
        games = []
        # pods -> nearest first-round site for the pod's top seed (each site hosts 2 pods)
        site_load = {s[2]: 0 for s in fr_sites}
        pod_site = {}
        tops = []
        for reg in regions:
            for k, pod in enumerate(PODS):
                e = self.E[(self.E["region"] == reg) & (self.E["seed"] == min(pod))]
                tid = e["teams"].iloc[0][0] if len(e) else None
                tops.append((min(pod), reg, k, tid))
        for seed, reg, k, tid in sorted(tops):
            best, bd = None, 1e9
            for s in fr_sites:
                if site_load[s[2]] >= 2 or tid is None:
                    continue
                t = self.T.loc[tid]
                dd = np.hypot(t["lat"] - s[0], t["lon"] - s[1])
                if dd < bd:
                    best, bd = s, dd
            best = best or (fr_sites[0] if fr_sites else (np.nan, np.nan, None))
            if best[2] in site_load:
                site_load[best[2]] += 1
            pod_site[(reg, k)] = best
        champs = {}
        for reg in regions:
            slots = {}
            for seed in SEED_ORDER:
                e = self.E[(self.E["region"] == reg) & (self.E["seed"] == seed)]
                if not len(e):
                    continue
                teams = e["teams"].iloc[0]
                if len(teams) == 2:
                    d = self.play({teams[0]: 1.0}, {teams[1]: 1.0}, op_site)
                    for t in teams:
                        reach.setdefault(t, [1.0] + [0.0] * 6)
                        reach[t][0] = d[t]
                    games.append(dict(round=0, region=reg, seed=seed, site=op_site[2], dist=d, kids=[("t", teams[0]), ("t", teams[1])], sitell=op_site))
                    slots[seed] = (d, ("g", len(games) - 1))
                else:
                    slots[seed] = ({teams[0]: 1.0}, ("t", teams[0]))
                    reach.setdefault(teams[0], [1.0] + [0.0] * 6)
            level = [slots[s] for s in SEED_ORDER if s in slots]
            rnd = 1
            while len(level) > 1:
                nxt = []
                for i in range(0, len(level), 2):
                    pod = i * (2 ** (rnd - 1)) // 4 if rnd <= 2 else None
                    site = pod_site[(reg, (i * 2 ** (rnd - 1)) // 4)] if rnd <= 2 else reg_site[reg]
                    d = self.play(level[i][0], level[i + 1][0], site)
                    for t, v in d.items():
                        reach[t][rnd] = v
                    games.append(dict(round=rnd, region=reg, slot=i // 2, site=site[2], dist=d,
                                      kids=[level[i][1], level[i + 1][1]], sitell=site))
                    nxt.append((d, ("g", len(games) - 1)))
                level = nxt
                rnd += 1
            champs[reg] = level[0]
        pairs = cfg.get("final_four_pairs", [regions[:2], regions[2:]])
        semis = []
        for a, b in pairs:
            d = self.play(champs[a][0], champs[b][0], ff_site)
            for t, v in d.items():
                reach[t][5] = v
            games.append(dict(round=5, region=f"{a}/{b}", slot=0, site=ff_site[2], dist=d,
                              kids=[champs[a][1], champs[b][1]], sitell=ff_site))
            semis.append((d, ("g", len(games) - 1)))
        d = self.play(semis[0][0], semis[1][0], ff_site)
        for t, v in d.items():
            reach[t][6] = v
        games.append(dict(round=6, region="Final", slot=0, site=ff_site[2], dist=d,
                          kids=[semis[0][1], semis[1][1]], sitell=ff_site))
        self.reach, self.games = reach, games
        return self

    def picks(self):
        """Pool-optimal (top-down by advancement probability) and most-likely (bottom-up pairwise) brackets."""
        g = self.games
        # pool-optimal: champion = argmax title prob, then each game's pick = consistent team with max P(win game)
        order = sorted(range(len(g)), key=lambda i: -g[i]["round"])
        forced, pool = set(), {}
        for i in order:
            d = g[i]["dist"]
            cand = [t for t in d if t in forced]
            pick = cand[0] if cand else max(d, key=d.get)
            pool[i] = pick
            forced.add(pick)
        # most likely: bottom-up, each game's pick = more likely winner of the two picked participants
        likely = {}
        def lk(node):
            kind, v = node
            return v if kind == "t" else likely[v]
        for i in sorted(range(len(g)), key=lambda i: g[i]["round"]):
            a, b = lk(g[i]["kids"][0]), lk(g[i]["kids"][1])
            p = self.pwin([a], [b], g[i]["sitell"])[0, 0]
            likely[i] = a if p >= 0.5 else b
        return pool, likely

    def to_json(self, info: pd.DataFrame) -> dict:
        pool, likely = self.picks()
        nm = info.set_index("team_id")
        seed_of, reg_of = {}, {}
        for r in self.E.itertuples():
            for t in r.teams:
                seed_of[t], reg_of[t] = int(r.seed), r.region
        teams = []
        for t, r in self.reach.items():
            teams.append(dict(id=t, seed=seed_of.get(t), region=reg_of.get(t), name=nm["name"].get(t),
                              opening=bool(self.E.apply(lambda e: t in e["teams"] and len(e["teams"]) == 2, axis=1).any()),
                              p=[round(float(x), 4) for x in r]))
        teams.sort(key=lambda x: -x["p"][6])
        games = []
        for i, gm in enumerate(self.games):
            top = sorted(gm["dist"].items(), key=lambda kv: -kv[1])[:6]
            games.append(dict(round=gm["round"], region=gm["region"], seed=gm.get("seed"), slot=gm.get("slot"),
                              site=gm["site"], pick=pool[i], likely=likely[i],
                              kids=[k[1] if k[0] == "t" else f"g{k[1]}" for k in gm["kids"]], top=[[t, round(float(v), 4)] for t, v in top]))
        return dict(projected=self.projected, rounds=ROUND_NAMES, teams=teams, games=games,
                    regions=[r["name"] for r in self.cfg["regions"]], final_four_pairs=self.cfg.get("final_four_pairs"),
                    sites=dict(regions={r["name"]: r.get("site") for r in self.cfg["regions"]},
                               final_four=self.cfg.get("final_four_site")))


def build(season: int, T, models, info: pd.DataFrame) -> dict:
    cfg = config(season)
    E = actual_field(season, cfg) if date.today() >= date(season, 3, 10) else None
    projected = E is None
    if projected:
        E = projected_field(T, info, cfg)
    return Bracket(T, models, E, cfg, projected).run().to_json(info)
