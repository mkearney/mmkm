"""Write live site data: live.json (ratings, team vectors, model, upcoming games), bracket.json, history."""
from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import bracket as bracket_mod
from .live import load_models, power, predict_games, team_state, upcoming
from .paths import MODEL, SITE_DATA


def _clean(x):
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else round(float(x), 4)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


def write(name, obj):
    SITE_DATA.mkdir(parents=True, exist_ok=True)
    (SITE_DATA / name).write_text(json.dumps(_clean(obj), separators=(",", ":"), allow_nan=False))


def records(games: pd.DataFrame) -> dict:
    w = {}
    for r in games.itertuples():
        hw = r.home_score > r.away_score
        for t, win in ((r.home_id, hw), (r.away_id, not hw)):
            a = w.setdefault(t, [0, 0])
            a[0 if win else 1] += 1
    return {k: f"{v[0]}-{v[1]}" for k, v in w.items()}


def update_history(rank: pd.Series, today: str) -> dict:
    f = SITE_DATA / "power_history.json"
    h = json.loads(f.read_text()) if f.exists() else {"dates": [], "ranks": {}}
    if h["dates"] and h["dates"][-1] == today:
        h["dates"].pop()
        for v in h["ranks"].values():
            if len(v) > len(h["dates"]):
                v.pop()
    h["dates"].append(today)
    for t in set(h["ranks"]) | set(rank.index):
        h["ranks"].setdefault(t, [None] * (len(h["dates"]) - 1))
        h["ranks"][t] = (h["ranks"][t] + [None] * len(h["dates"]))[:len(h["dates"]) - 1]
        h["ranks"][t].append(int(rank[t]) if t in rank.index else None)
    if len(h["dates"]) > 90:
        h["dates"] = h["dates"][-90:]
        h["ranks"] = {k: v[-90:] for k, v in h["ranks"].items()}
    write("power_history.json", h)
    return h


def export_live(season: int, style_df: pd.DataFrame, style_tr: dict, directory: pd.DataFrame):
    M = load_models()
    T, extra = team_state(season, style_df, style_tr)
    P = power(T, M)
    T = T.join(P)
    d = directory.set_index("team_id")
    info = style_df.set_index("team_id")
    rec = records(extra["games"])
    c_av = float(M["full"].coefficients()["avail"])
    T["adj_o"] = T["mu"] + T["k_o"]
    T["adj_d"] = T["mu"] + T["k_d"]
    T["adj_em"] = T["k_o"] - T["k_d"]
    T["tempo"] = T["mu_t"] + T["k_t"]
    T["rank"] = T["power"].rank(ascending=False, method="min").astype(int)
    T["rank_o"] = T["adj_o"].rank(ascending=False, method="min").astype(int)
    T["rank_d"] = T["adj_d"].rank(ascending=True, method="min").astype(int)
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    hist = update_history(T["rank"], today)
    prev_idx = max(0, len(hist["dates"]) - 8)  # ~a week ago
    pl = extra["players"]
    teams = []
    for tid, r in T.iterrows():
        mem = {b: int(np.argmax(style_tr[b]["membership"][info.index.get_loc(tid)])) for b in style_tr}
        inj = pl[(pl["team_id"] == tid) & (pl["impact"].abs() > 0.05)].sort_values("impact")
        hr = hist["ranks"].get(tid, [])
        teams.append(dict(
            id=tid, name=d["location"].get(tid, info["team_name"].get(tid)), full=info["team_name"].get(tid),
            abbr=info["team_abbr"].get(tid), conf=info["conf"].get(tid), logo=d["logo"].get(tid), color=d["color"].get(tid),
            wl=rec.get(tid, "0-0"), power=r["power"], win_pct=r["win_pct"], rank=int(r["rank"]),
            prev_rank=hr[prev_idx] if len(hr) > prev_idx else None,
            adj_o=r["adj_o"], adj_d=r["adj_d"], adj_em=r["adj_em"], rank_o=int(r["rank_o"]), rank_d=int(r["rank_d"]),
            tempo=r["tempo"], em_sd=float(np.hypot(r["k_o_sd"], r["k_d_sd"])),
            inj_pts=c_av * r["avail"] * 0.7,
            injuries=[dict(name=x.name, status=x.status, pts=c_av * x.impact * 0.7) for x in inj.itertuples()],
            arch=mem,
            v=dict(k_o=r["k_o"], k_d=r["k_d"], k_t=r["k_t"], r_em=r["r_adj_em"], avail=r["avail"], lat=r["lat"], lon=r["lon"],
                   of=[r[f"of{k}"] for k in range(style_tr["offense"]["scores"].shape[1])],
                   df=[r[f"df{k}"] for k in range(style_tr["defense"]["scores"].shape[1])],
                   ro=[r[f"ro{k}"] for k in range(style_tr["roster"]["scores"].shape[1])]),
        ))
    teams.sort(key=lambda x: x["rank"])
    # upcoming games
    try:
        U = predict_games(T, M, upcoming(7))
    except Exception as e:  # noqa: BLE001
        print("upcoming games unavailable:", e)
        U = pd.DataFrame()
    games = [dict(id=g.game_id, date=g.date, home=g.home_id, away=g.away_id, neutral=bool(g.neutral), venue=g.venue,
                  city=g.city, state=g.state, note=g.note, home_pts=g.home_pts, away_pts=g.away_pts, p_home=g.p_home,
                  margin=g.margin, sigma=g.sigma, edge=g.edge) for g in U.itertuples()] if len(U) else []
    cfg = bracket_mod.config(season)
    sites = []
    for s in [r["site"] for r in cfg.get("regions", [])] + cfg.get("first_round_sites", []) + \
            cfg.get("opening_sites", []) + [cfg.get("final_four_site")]:
        if s:
            la, lo, nm = bracket_mod.site_ll(s)
            sites.append(dict(name=nm, lat=la, lon=lo))
    sites = list({s["name"]: s for s in sites}.values())
    live = dict(season=season, updated=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
                n_injuries=int(len(extra["injuries"])), teams=teams, games=games, sites=sites,
                model=dict(full=M["full"].to_json(), core=M["core"].to_json(),
                           mu=float(T["mu"].iloc[0]), mu_t=float(T["mu_t"].iloc[0])),
                backtest=json.loads((MODEL / "backtest.json").read_text()) if (MODEL / "backtest.json").exists() else None)
    write("live.json", live)
    binfo = pd.DataFrame({"team_id": T.index, "name": [d["location"].get(t, info["team_name"].get(t)) for t in T.index],
                          "conf": info["conf"].reindex(T.index).to_numpy(), "power": T["power"].to_numpy()})
    try:
        B = bracket_mod.build(season, T, M, binfo)
        write("bracket.json", B)
    except Exception as e:  # noqa: BLE001
        print("bracket failed:", e)
    return live
