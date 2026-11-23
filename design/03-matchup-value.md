# Step 3: Can style earn predictive value through matchups?

*Question: styles describe identity, not quality. Can we make sure they add predictive value, through matchups or through how
they interact with performance? Example: a team that shoots 3s well but gets many of them in transition, facing a team that gets back.*

All tests are forward-chained 2019–2026. Each game uses team data from the day before. Every variant is added on top of the
core model (dynamic rating + home + travel + rest + availability). Code: `research/step3_matchups.py`, `research/step3_variance.py`.
Sample: games after Dec 1, which is when the richer point-in-time snapshots exist.

## 1. Margin: four ways to give style matchup value

| Added to core | Log loss Δ, all games [95% CI] | NCAA tourney Δ |
|---|---|---|
| F1 style-factor clashes + style main effects (**live model**) | **−0.0009** [−0.0012, −0.0006] | +0.0012 (noise) |
| F2 raw tendency clashes: A's offense does X × B's defense allows X | +0.0001 [−0.0001, +0.0002] | −0.0002 |
| F3 execution × opportunity: A good at X × B allows X; 3-way A good at X × A relies on X × B allows X; B defends X well × A relies on X | 0.0000 [−0.0001, +0.0001] | +0.0002 |
| F2 + F3 | +0.0001 | +0.0001 |
| F4 *learned* low-rank matchup dimensions (supervised "styles" on ~60 raw features) | +0.0014 (overfits) | +0.0033 |

Largest F3 effects (points of margin per 1 SD of the term): 3P% × 3PA-reliance × opponent concedes 3s, +0.08.
Transition efficiency × transition reliance × leaky transition D, −0.07. **Your example (3P% × opponent transition D), +0.05.**
The signs are mostly sensible, but each effect is about 1/200th of a game's typical uncertainty (σ ≈ 11 points).

## 2. Mechanism: do styles interact on the floor?

Realized game stats, predicted from the offense's tendency and the defense's allowance (train 2017–21, test 2022–26):

| Stat | R², additive | R², + interaction |
|---|---|---|
| 3PA rate | 0.3416 | 0.3418 |
| Transition rate | 0.2422 | 0.2434 |
| Turnover rate | 0.1629 | 0.1634 |
| Rim rate | 0.2291 | 0.2293 |

What happens in a game is close to **additive**: the offense's tendency plus what the defense allows, with almost no compounding.
The offense controls its shot diet roughly 1.5–2× more than the defense does.

## 3. Uncertainty instead of margin?

Letting game σ depend on style (3PA volume, turnovers, pressure, transition, FT rate) made no difference: Δ +0.0001 on all games,
+0.0008 in the tourney. 3-heavy matchups are only ~1% more volatile per SD. Tourney games as a whole are ~7% more volatile.

## Conclusion

You can't *force* style to be predictive. Supervising it (F4) overfits and makes predictions worse. In 2015–2026 college
basketball, matchup effects point the intuitive way but are about 0.05–0.15 points per SD, far below game noise. The style value
that holds up out of sample is **main effects**: styles that beat their efficiency rating (getting back in transition, making
opponents burn clock, funnelling them into mid-range, size). The live model already includes those, plus the factor clashes,
heavily regularized.

So the model keeps style where it validates (main effects and regularized clashes). On the site, matchup tables are explanatory:
they show *why* two teams' styles clash, with honest, small point values.

Revisit after 2026-27. ESPN's detailed shot data (pull-ups, drives, lobs, corner 3s) starts in 2025-26, so pick-and-roll and
drop-coverage-type matchups can't be tested until we have two or more seasons of it.
