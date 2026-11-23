"""Live team state + any-matchup predictions + Power ratings + upcoming games."""
from __future__ import annotations

import pickle
from datetime import date, timedelta

import numpy as np
import pandas as pd

from . import injuries
from .backtest import load_continuity, rating_params
from .espn import BASE, get_json
from .gamedata import games_table
from .geo import gazetteer, haversine_mi, MANUAL, _norm
from .paths import DATA, MODEL, PROC
from .players import V_REP, load_player_games, player_values, season_rates
from .ratings import RatingEngine
from .torvik import espn_directory

CACHE = DATA / "cache"


def load_models():
    with open(MODEL / "game_models.pkl", "rb") as fh:
        return pickle.load(fh)


# ------------------------------------------------------------------ availability now
def availability_now(season: int, G: pd.DataFrame, beta: np.ndarray, directory: pd.DataFrame):
    pg = load_player_games(season, G[G["season"] == season])
    a = season_rates(pg)
    prior = None
    pf = MODEL / f"player_values_{season - 1}.parquet"
    if pf.exists():
        prior = pd.read_parquet(pf)["v"]
    else:
        try:
            pa = season_rates(load_player_games(season - 1, G[G["season"] == season - 1]))
            prior = player_values(pa, beta).groupby(level=0).mean()
        except FileNotFoundError:
            pass
    a["v"] = player_values(a, beta, prior).to_numpy()
    tgames = pg.groupby("team_id")["game_id"].nunique()
    gp = pg.groupby(["team_id", "athlete_id"])["played"].sum()
    a["p"] = (a.set_index(["team_id", "athlete_id"]).index.map(gp).to_numpy() / a["team_id"].map(tgames).to_numpy()).clip(0.05, 1)
    # missed last two team games?
    last2 = pg.sort_values("date").groupby("team_id")["game_id"].apply(lambda s: list(dict.fromkeys(s))[-2:])
    lp = pg[pg.apply(lambda r: r["game_id"] in last2.get(r["team_id"], []), axis=1)]
    recent = lp.groupby(["team_id", "athlete_id"])["played"].sum()
    a["recent"] = a.set_index(["team_id", "athlete_id"]).index.map(recent).fillna(0).to_numpy()
    a["name"] = a["athlete_id"].map(pg.groupby("athlete_id")["name"].first())
    a["avail"] = a["p"]
    a["status"] = ""
    heur = (a["recent"] == 0) & (a["share"] >= 0.05) & (a["p"] >= 0.5) & a["team_id"].map(tgames).ge(4)
    a.loc[heur, "avail"] = 0.25
    a.loc[heur, "status"] = "missed last 2 games"
    rep = injuries.report(directory, a[["team_id", "athlete_id", "name"]])
    for r in rep.dropna(subset=["athlete_id"]).itertuples():
        m = (a["team_id"] == r.team_id) & (a["athlete_id"] == r.athlete_id)
        a.loc[m, "avail"] = r.avail
        a.loc[m, "status"] = f"{r.status} ({r.injury})" if r.injury else str(r.status)
    m = a["share"] >= 0.02
    a["impact"] = np.where(m, 5 * (a["avail"] - a["p"]) * (a["share"] / a["p"]) * (a["v"] - V_REP), 0.0)
    team_adj = a.groupby("team_id")["impact"].sum()
    return team_adj, a, rep


# ------------------------------------------------------------------ team state
def team_state(season: int, style_df: pd.DataFrame, style_tr: dict) -> tuple[pd.DataFrame, dict]:
    G = games_table()
    p = rating_params()
    eng = RatingEngine(p)
    sf = MODEL / f"rating_state_{season - 1}.parquet"
    if sf.exists():  # resume from saved end-of-last-season state (daily refresh only has the live season)
        st = pd.read_parquet(sf)
        eng.run(G[G["season"] == season], load_continuity(), record=False, init=st,
                init_mu=(float(st["mu"].iloc[0]), float(st["mu_t"].iloc[0])))
    else:
        eng.run(G, load_continuity(), record=False)
    kt = eng.team_table().set_index("team_id")
    directory = espn_directory()
    beta = np.load(MODEL / "player_beta.npy")
    adj, players, rep = availability_now(season, G, beta, directory)
    S = style_df[["team_id", "adj_em"]].rename(columns={"adj_em": "r_adj_em"}).copy()
    for b, pfx in (("offense", "of"), ("defense", "df"), ("roster", "ro")):
        for k in range(style_tr[b]["scores"].shape[1]):
            S[f"{pfx}{k}"] = style_tr[b]["scores"][:, k]
    S = S.set_index("team_id")
    T = S.join(kt, how="left")
    T["avail"] = adj.reindex(T.index).fillna(0.0)
    home = pd.read_csv(MODEL / "team_home_geo.csv", dtype={"team_id": str}).set_index("team_id")
    T["lat"], T["lon"] = home["lat"].reindex(T.index), home["lon"].reindex(T.index)
    T["mu"], T["mu_t"] = eng.state["mu"], eng.state["mu_t"]
    return T, dict(players=players, injuries=rep, engine=eng, games=G[G["season"] == season])


# ------------------------------------------------------------------ predictions
def pair_frame(T: pd.DataFrame, A, B, loc, vlat=None, vlon=None) -> pd.DataFrame:
    """A = home side when loc == 1 (neutral when 0). vlat/vlon: venue for travel (neutral games)."""
    a, b = T.loc[A], T.loc[B]
    poss = (a["mu_t"].to_numpy() + a["k_t"].to_numpy() + b["k_t"].to_numpy()).clip(55, 85)
    X = pd.DataFrame({"poss": poss, "loc": np.asarray(loc, float)})
    X["k_margin"] = ((a["k_o"].to_numpy() - a["k_d"].to_numpy()) - (b["k_o"].to_numpy() - b["k_d"].to_numpy())) * poss / 100
    X["r_margin"] = (a["r_adj_em"].to_numpy() - b["r_adj_em"].to_numpy()) * poss / 100
    if vlat is not None:
        ma = haversine_mi(a["lat"].to_numpy(), a["lon"].to_numpy(), np.asarray(vlat, float), np.asarray(vlon, float))
        mb = haversine_mi(b["lat"].to_numpy(), b["lon"].to_numpy(), np.asarray(vlat, float), np.asarray(vlon, float))
        X["travel"] = np.nan_to_num(np.log1p(mb) - np.log1p(ma))
        X["home_miles"], X["away_miles"] = ma, mb
    else:
        X["travel"] = 0.0
    X["rest"] = 0.0
    X["avail"] = (a["avail"].to_numpy() - b["avail"].to_numpy()) * poss / 100
    for c in [c for c in T.columns if c[:2] in ("of", "df", "ro") and c[2:].isdigit()]:
        X[f"a_{c}"] = a[c].to_numpy()
        X[f"b_{c}"] = b[c].to_numpy()
    return X


def predict(models, X):
    mu, sig, p = models["full"].predict(X)
    core = models["core"].predict_mu(X)
    return mu, sig, p, mu - core


def power(T: pd.DataFrame, models) -> pd.DataFrame:
    ids = T.index.to_numpy()
    A = np.repeat(ids, len(ids)); B = np.tile(ids, len(ids))
    k = A != B
    X = pair_frame(T, A[k], B[k], np.zeros(k.sum()))
    mu, sig, p, edge = predict(models, X)
    df = pd.DataFrame({"A": A[k], "mu": mu * 70 / X["poss"].to_numpy(), "p": p, "edge": edge})
    g = df.groupby("A")
    return pd.DataFrame({"power": g["mu"].mean(), "win_pct": g["p"].mean()})


# ------------------------------------------------------------------ upcoming games
def upcoming(days: int = 7) -> pd.DataFrame:
    gz = gazetteer()
    rows = []
    for d in range(days + 1):
        day = date.today() + timedelta(days=d)
        js = get_json(f"{BASE}/scoreboard?dates={day:%Y%m%d}&groups=50&limit=500") or {}
        for e in js.get("events", []):
            c = e["competitions"][0]
            st = e.get("status", {}).get("type", {})
            if st.get("completed"):
                continue
            t = {x["homeAway"]: x for x in c["competitors"]}
            if "home" not in t:
                continue
            ad = (c.get("venue") or {}).get("address") or {}
            key = (_norm(ad.get("city")), str(ad.get("state") or "").lower())
            ll = MANUAL.get(key) or gz.get(key)
            notes = c.get("notes") or []
            rows.append(dict(game_id=e["id"], date=e.get("date"), home_id=t["home"]["team"]["id"],
                             away_id=t["away"]["team"]["id"], neutral=bool(c.get("neutralSite")),
                             venue=(c.get("venue") or {}).get("fullName"), city=ad.get("city"), state=ad.get("state"),
                             vlat=ll[0] if ll else np.nan, vlon=ll[1] if ll else np.nan,
                             note=notes[0].get("headline", "") if notes else "",
                             home_seed=(t["home"].get("curatedRank") or {}).get("current"),
                             away_seed=(t["away"].get("curatedRank") or {}).get("current")))
    return pd.DataFrame(rows)


def predict_games(T, models, games: pd.DataFrame) -> pd.DataFrame:
    g = games[games["home_id"].isin(T.index) & games["away_id"].isin(T.index)].reset_index(drop=True)
    if g.empty:
        return g
    X = pair_frame(T, g["home_id"].to_numpy(), g["away_id"].to_numpy(), np.where(g["neutral"], 0.0, 1.0),
                   g["vlat"].to_numpy(), g["vlon"].to_numpy())
    X.loc[~g["neutral"].to_numpy(), "travel"] = 0.0  # true home games: home edge carries it
    mu, sig, p, edge = predict(models, X)
    pts = (T.loc[g["home_id"], "mu"].to_numpy() / 100) * X["poss"].to_numpy()
    return g.assign(margin=mu, sigma=sig, p_home=p, edge=edge, poss=X["poss"],
                    home_pts=pts + mu / 2, away_pts=pts - mu / 2)
