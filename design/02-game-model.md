# Step 2: Game Model, Ratings & Bracket

*Status: **built** (Nov 2026). Decisions: dynamic Kalman/Glicko rating as the core (ridge/EB snapshot rating as a second input); injuries via Covers + Rotowire + overrides + missed-games heuristic (approach borrowed from mmai); betting lines as a benchmark only; bracket output = pool-optimal + most-likely; neural network tested as a challenger.*

### Results (forward-chained 2019–2026; log loss)

| Model | All games (43,291) | NCAA tourney (468) | Tourney games with closing line (334) |
|---|---|---|---|
| Biweekly ridge rating (first experiment, M0) | 0.5605 | 0.5616 | – |
| **Dynamic rating + home** | 0.5344 | **0.5408** | **0.5568** |
| + travel, rest, availability | 0.5340 | 0.5416 | 0.5576 |
| **+ style & matchup interactions (live)** | **0.5332** | 0.5430 | 0.5599 |
| Neural two-tower challenger (3 seeds) | 0.5344 | 0.5521 | – |
| Closing betting line (benchmark) | – | – | 0.5567 |

The dynamic rating gave the biggest gain. Style and interactions help on all games (−0.0008 log loss vs. core, 95% CI excludes 0). On tournament games the difference is within noise. The neural network doesn't beat the linear model and isn't used.

## 1. First experiment: does style help predict games?

`research/step2_matchup_experiment.py`. **No leakage:** each game is predicted from team snapshots dated before game day. Snapshots are taken every 14 days plus a Selection Sunday snapshot (`mmkm/snapshots.py`). Forward-chained backtest: train on seasons before *S*, test on *S*, for *S* = 2019–2026. That covers 48,035 games, 34,534 of them in test seasons, including 468 NCAA tournament games.

| Model | All games: RMSE | log loss | acc | Tourney: RMSE | log loss | acc |
|---|---|---|---|---|---|---|
| **M0** quality only (our AdjEM gap × pace + home) | 11.51 | 0.5605 | 70.5% | 12.21 | **0.5616** | 69.2% |
| **M1** + style main effects & O×D / roster×roster interactions (ridge) | **11.45** | **0.5580** | 70.6% | 12.22 | 0.5660 | 70.5% |
| **M2** + nonlinear style (gradient boosting on residuals) | 11.47 | 0.5595 | 70.7% | 12.29 | 0.5665 | 70.7% |

Change in log loss vs. M0, with a paired bootstrap 95% CI:
- All games, M1: **−0.0024 [−0.0032, −0.0017]**. Real, but small.
- Tournament, M1: +0.0044 [−0.0019, +0.0111]. Not distinguishable from zero. 468 games is too few to detect an effect this size.

**What it means**

1. **Style carries real but modest signal.** Most of it comes from style *main effects* rather than *interactions*. These are styles that win more than their efficiency rating suggests: getting back in transition, funnelling opponents to mid-range, making opponents burn clock, playing fast, frontcourt size, traditional bigs.
2. **Pure matchup interactions are small.** The largest interaction, *Shot Diet × Clock Burn*, is worth about 0.15 points of margin per SD. That is consistent with the step-1 hypothesis, but it is a second-order effect.
3. **The biggest lever is the rating itself.** The fitted coefficient on our quality margin is **1.23**, not 1.0. Our ratings are too compressed: too much shrinkage, 14-day-stale snapshots, no recency weighting, no blowout handling. This matches the step-1 comparison with Barttorvik, where our spread was narrower. Fixing the base rating should be worth more than everything style adds.
4. Home court is worth **+2.7 points**.

Caveats: the style model was fit on end-of-season data from all seasons. That is unsupervised (no game outcomes), but the factor definitions saw the test seasons. Personnel heights and roles are end-of-season Barttorvik values.

## 2. Proposed architecture

```
                 ┌───────────── daily, point-in-time ─────────────┐
 games ─► (A) Dynamic team rating  ──►  off/def strength ± uncertainty, pace
 PBP   ─► (B) Style layer (step 1)  ──►  O/D/personnel factor scores
 box   ─► (C) Player layer          ──►  player value, expected availability → roster-adjusted strength
 venues─► (D) Context               ──►  home/neutral, travel distance, rest days, altitude
                                   │
                          (E) Game model:  margin ~ N(μ, σ)   μ = quality gap × pace + home/travel
                                                              + style main effects + regularized O×D interactions
                                                              + availability adjustment
                                   │
              ┌────────────────────┼─────────────────────┐
     Power ratings (daily)   Game predictions (site)   Bracket simulator (Monte Carlo, 2027)
```

**(A) Dynamic rating.** Replace static season fits with a **Bayesian state-space rating**: a Kalman filter on each team's offensive and defensive efficiency. Strength drifts game to game, season-to-season carryover is learned, and blowouts are capped. In effect it is an Elo whose updates scale with uncertainty and are split into offense and defense. Ratings and their SDs update after every game. Tune on log loss over 2016–2026, with the current ridge/EB ratings kept as an ensemble member.

**(B) Style.** Feed factor scores into (E) as main effects plus a ridge-penalized O×D interaction set. Keep **learned interaction coefficients** (offense factor *i* × defense factor *j*) as the matchup layer. These replace the step-1 rules on the site, so "matchup implications" become learned effects with sizes in points.

**(C) Players and injuries.** No free injury feed exists: ESPN's NCAA injuries endpoint returns empty, which I checked. Proposal:
- **Player value** from our own on/off stints (we already reconstruct lineups), shrunk toward a box-score prior (usage, efficiency, rebounding, steals and blocks, height).
- **Expected availability** from recent box scores. A player who missed the last *k* games is flagged probably out, and a returning player is flagged back.
- An **`availability_overrides.csv`** you can edit for known injuries or suspensions. The model honors it immediately.
- Team strength adjusts by the minutes-weighted value of missing players versus their likely replacements.

**(D) Proximity.** Geocode each team's home venue (from ESPN venue city) and every game venue using the free US Census gazetteer (verified reachable). Features: distance difference, crossing time zones, and an "effective home crowd" term on neutral sites. Validate on neutral-site regular-season games, then on the tournament.

**(E) Deep learning?** Given how weak the pure interaction signal is, a neural matchup model (team-style embeddings → margin) is unlikely to beat a regularized linear model on about 50k games. I'll still run it as a challenger (a small two-tower MLP on style plus player vectors, trained on rating residuals) and keep it only if it wins out of sample.

**Bracket (2027).** When the bracket is released, simulate the tournament about 100k times. Each simulation uses pairwise win probabilities, Selection Sunday ratings with their uncertainty, venue distances for each site, and availability. Outputs: each team's probability of reaching each round, the single most likely bracket, and a pool-optimal bracket.

**Evaluation.** Primary: log loss and Brier on 2019–2026 tournament games, plus all games for statistical power. Benchmarks: M0 above, plus **closing betting spreads**, which ESPN summaries include in recent seasons.

## 3. Open decisions **[DECIDE]**

1. **Rating engine:** (a) a dynamic Kalman/Elo-style rating as the core, with the ridge/EB rating as an ensemble member *(recommended)*, or (b) just tune the current ridge/EB rating (recency weights, less shrinkage, blowout cap, daily snapshots).
2. **Injuries:** box-score-inferred availability plus a manual override CSV *(recommended)*, or ignore availability for now.
3. **Betting lines:** (a) benchmark only *(recommended: keeps the model independent)*, or (b) also a model input. Lines exist only one round at a time, so they can't help with a full pre-tournament bracket.
4. **Bracket output for 2027:** most likely bracket, pool-optimal bracket for a standard 1-2-4-8-16-32 scoring pool, or both *(recommended)*.
5. **Neural challenger:** run it *(recommended, as a challenger only)* or skip it.
