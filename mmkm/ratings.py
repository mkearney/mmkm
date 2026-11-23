"""Dynamic team ratings: a Glicko/Kalman-style filter on offensive & defensive efficiency and tempo.

State per team (points per 100 possessions vs. league average, neutral court):
    o  offense (higher = better),  d  defense allowed (lower = better),  t  tempo (possessions/40 above avg)
each with a variance. For each game, A's offensive efficiency y = 100*ptsA/poss is observed:
    y = mu + o_A + d_B + h*loc_A + e,   Var(e) = R * 70/poss
Updates use a diagonal (per-team independent) Kalman step; residuals are Huber-capped so blowouts
don't swamp the signal. Between games team variances grow by q per day; between seasons ratings
regress toward a prior whose weight depends on returning minutes (roster continuity).

Every game gets the PRE-game state recorded, so the output is leak-free by construction.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd


@dataclass
class RatingParams:
    R: float = 150.0            # obs noise variance (pts/100)^2 for a 70-poss game
    q: float = 0.08             # daily random-walk variance
    cap: float = 30.0           # Huber cap on residual (pts/100)
    h: float = 1.6              # home edge per side (pts/100): home offense +h, away offense -h
    rho0: float = 0.45          # season carryover with zero returning minutes
    rho1: float = 0.40          # extra carryover per unit returning minutes share
    rho_t: float = 0.25         # extra carryover per unit transfer-in share
    carry_var: float = 18.0     # extra variance at season start
    init_var: float = 60.0      # variance for a brand-new team
    new_mean: float = -6.0      # starting o (and -d) for brand-new D-I teams
    tR: float = 9.0             # tempo obs noise
    tq: float = 0.01
    t_rho: float = 0.6


class RatingEngine:
    def __init__(self, params: RatingParams | None = None):
        self.p = params or RatingParams()

    def run(self, games: pd.DataFrame, cont: pd.DataFrame | None = None, record: bool = True,
            init: pd.DataFrame | None = None, init_mu: tuple | None = None):
        """init: saved end-of-season state (team_id, o, d, t, Po, Pd, Pt, season) to continue from."""
        p = self.p
        g = games.sort_values(["date", "game_id"]).reset_index(drop=True)
        ids = np.r_[g["home_id"].to_numpy(), g["away_id"].to_numpy()]
        if init is not None:
            ids = np.r_[init["team_id"].to_numpy(), ids]
        teams = pd.Index(pd.unique(ids))
        T = len(teams)
        o = np.zeros(T); d = np.zeros(T); t = np.zeros(T)
        Po = np.full(T, p.init_var); Pd = np.full(T, p.init_var); Pt = np.full(T, 25.0)
        last = np.full(T, -1, dtype=np.int64)  # last day index each team was updated
        seen_season = np.full(T, -1)
        if init is not None:
            k = teams.get_indexer(init["team_id"])
            o[k], d[k], t[k] = init["o"], init["d"], init["t"]
            Po[k], Pd[k], Pt[k] = init["Po"], init["Pd"], init["Pt"]
            seen_season[k] = init["season"]
        hi = teams.get_indexer(g["home_id"]); ai = teams.get_indexer(g["away_id"])
        loc = np.where(g["neutral"].to_numpy(), 0.0, 1.0)
        poss = g["poss"].to_numpy(float)
        mins = g["minutes"].to_numpy(float)
        yh = 100 * g["home_score"].to_numpy(float) / poss
        ya = 100 * g["away_score"].to_numpy(float) / poss
        tempo = poss * 40 / mins
        day = ((g["date"] - g["date"].min()).dt.days).to_numpy()
        season = g["season"].to_numpy()
        cmap = {}
        if cont is not None:
            for r in cont.itertuples():
                cmap[(r.season, r.team_id)] = (r.returning, r.transfer_in)
        mu, mu_t = init_mu if init_mu else (103.0, 68.0)
        out = np.zeros((len(g), 12)) if record else None
        cur_season = None
        first_season = (season.min() if len(season) else None) if init is None else -1
        for i in range(len(g)):
            s = season[i]
            if s != cur_season:
                cur_season = s
            for k in (hi[i], ai[i]):
                if seen_season[k] != s:  # season rollover for this team
                    if seen_season[k] == -1:
                        nm = 0.0 if s == first_season else p.new_mean
                        o[k], d[k] = nm, -nm
                        Po[k] = Pd[k] = p.init_var
                    else:
                        ret, tin = cmap.get((s, teams[k]), (0.55, 0.05))
                        rho = np.clip(p.rho0 + p.rho1 * ret + p.rho_t * tin, 0, 1)
                        o[k] *= rho; d[k] *= rho
                        Po[k] = rho ** 2 * Po[k] + p.carry_var
                        Pd[k] = rho ** 2 * Pd[k] + p.carry_var
                        t[k] *= p.t_rho; Pt[k] = p.t_rho ** 2 * Pt[k] + 4.0
                    seen_season[k] = s
                    last[k] = day[i]
                dt = max(0, day[i] - last[k])
                Po[k] += p.q * dt; Pd[k] += p.q * dt; Pt[k] += p.tq * dt
                last[k] = day[i]
            A, B = hi[i], ai[i]
            if record:
                out[i] = (o[A], d[A], o[B], d[B], Po[A], Pd[A], Po[B], Pd[B], t[A], t[B], mu, mu_t)
            Rg = p.R * 70.0 / poss[i]
            # home offense vs away defense
            for (off, de, y, sgn) in ((A, B, yh[i], 1.0), (B, A, ya[i], -1.0)):
                pred = mu + o[off] + d[de] + sgn * p.h * loc[i]
                r = np.clip(y - pred, -p.cap, p.cap)
                S = Po[off] + Pd[de] + Rg
                o[off] += Po[off] / S * r
                d[de] += Pd[de] / S * r
                Po[off] -= Po[off] ** 2 / S
                Pd[de] -= Pd[de] ** 2 / S
                mu += 0.002 * (y - sgn * p.h * loc[i] - mu)
            # tempo
            tp = mu_t + t[A] + t[B]
            r = np.clip(tempo[i] - tp, -15, 15)
            S = Pt[A] + Pt[B] + p.tR
            t[A] += Pt[A] / S * r; t[B] += Pt[B] / S * r
            Pt[A] -= Pt[A] ** 2 / S; Pt[B] -= Pt[B] ** 2 / S
            mu_t += 0.002 * (tempo[i] - mu_t)
        self.state = dict(teams=teams, o=o, d=d, t=t, Po=Po, Pd=Pd, Pt=Pt, mu=mu, mu_t=mu_t,
                          season=seen_season, last_day=last, day0=g["date"].min())
        if not record:
            return None
        cols = ["k_oA", "k_dA", "k_oB", "k_dB", "k_PoA", "k_PdA", "k_PoB", "k_PdB", "k_tA", "k_tB", "k_mu", "k_mut"]
        pre = pd.DataFrame(out, columns=cols)
        pre["game_id"] = g["game_id"].to_numpy()
        return pre

    @staticmethod
    def pre_margin(pre: pd.DataFrame, games: pd.DataFrame, h: float):
        """Pre-game expected home margin (points) from the ratings alone."""
        poss = (pre["k_mut"] + pre["k_tA"] + pre["k_tB"]).clip(55, 85)
        loc = np.where(games["neutral"].to_numpy(), 0.0, 1.0)
        em = (pre["k_oA"] - pre["k_dA"]) - (pre["k_oB"] - pre["k_dB"]) + 2 * h * loc
        return em * poss / 100, poss

    def save_state(self) -> pd.DataFrame:
        s = self.state
        return pd.DataFrame({"team_id": s["teams"], "o": s["o"], "d": s["d"], "t": s["t"], "Po": s["Po"],
                             "Pd": s["Pd"], "Pt": s["Pt"], "season": s["season"], "mu": s["mu"], "mu_t": s["mu_t"]})

    def team_table(self) -> pd.DataFrame:
        s = self.state
        return pd.DataFrame({"team_id": s["teams"], "k_o": s["o"], "k_d": s["d"], "k_t": s["t"],
                             "k_o_sd": np.sqrt(s["Po"]), "k_d_sd": np.sqrt(s["Pd"]), "k_season": s["season"],
                             "adj_o": s["mu"] + s["o"], "adj_d": s["mu"] + s["d"], "adj_em": s["o"] - s["d"],
                             "tempo": s["mu_t"] + s["t"]})


def params_dict(p: RatingParams) -> dict:
    return asdict(p)
