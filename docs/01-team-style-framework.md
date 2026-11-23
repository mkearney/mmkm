# Step 1: Team Style & Identity Framework

*Status: **built** (Nov 2026). Decisions taken: fit on 2015+, continuous factors + soft archetypes, names proposed by Claude and editable in `data/model/style_names.json`, separate offense/defense (+ personnel) identities, site shipped now.*

> **As built: data deviation.** ESPN's detailed shot text (pull-up, step-back, driving, floater, hook, distance) and shot coordinates exist **only from 2025-26 onward**. Earlier play-by-play just says "Layup / Jumper / Three Point Jumper / Dunk / Tip". So the factor model is trained on **core features available 2015–2026** (4,258 team-seasons). The rich 2026+ features (pull-up, iso, drive, lob, hook, short vs. long mid, corner 3) feed the cards, matchup clashes and evidence, and should join the factor model once 2026-27 completes. Result: 6 offense, 7 defense and 5 personnel factors; 7 / 6 / 6 archetypes. Style persistence year over year is 0.4–0.65 for most features (defensive FT% = 0.08, i.e. noise, as expected).

## 1. Does the hypothesis hold up?

Mostly, yes, with one refinement.

**WIN ~ quality + opponent quality + talent + style × opponent style + context** is a sound structure. The refinement: **style mostly matters as an interaction term.** On average, style tells you little about who wins once quality is known. Where it helps is in explaining *residuals*: why a team over- or under-performs its rating against a particular kind of opponent. So the framework has to:

1. Keep style **orthogonal to quality.** Style scores are computed after quality is regressed out, so being "elite" is not mistaken for a style.
2. Make style **continuous and multidimensional,** not a single label. The proof of concept (§7) found that hard clusters fit poorly (BIC prefers very few clusters) while continuous factors are clean and easy to read. Teams sit at positions along dimensions. Archetype labels are a readable summary on top of that, not the underlying model.
3. Produce outputs that a later model can use directly as **style-vs-style interaction features** (e.g., *opponent's rim-pressure × this team's rim protection*).

## 2. Data inventory (all free, verified reachable from this environment)

| Source | What it gives | History | Notes |
|---|---|---|---|
| **ESPN hidden API** (`site.api.espn.com` scoreboard + `summary?event=`) | Every D-I game: home/away/**neutral flag**, venue, team & player box scores, **full play-by-play** | PBP back to ~2006; **shot x/y coordinates ~2015+** | PBP includes shot type text (dunk, layup, tip, *pullup*, *turnaround*, *step-back*, distance in ft), **assister**, blocks, steals vs. dead-ball turnovers, foul types, **every substitution** (so lineups and stints can be reconstructed), timeouts, game clock. ~40–60 games/day in season. |
| **Barttorvik** CSV endpoints (`getadvstats.php?csv=1`, `{yr}_fffinal.csv`, `{yr}_team_results.csv`) | Player advanced stats (usage, ORtg/DRtg, BPM, rim/mid/3 attempts, dunks, **height**, **class**, **recruit rank**, **role label**), team four factors (offense + defense), tempo, adjusted efficiencies | 2008 to present, live for 2027 | Some pages sit behind a JS check; the CSV endpoints don't. CSVs have trailing commas. Use as a cross-check and as the talent/recruiting source, not as the base truth. |
| **Sports-Reference CBB** | Rosters, heights/weights, coaches, historical tourney results | Deep | Rate-limited (~20 req/min). Use sparingly for coach and roster metadata. |
| Venue geocoding (ESPN venue city → lat/lon) | Distance-to-game for "proximity advantage" | — | Needed later for tourney context; noted here because it's cheap to collect now. |

**Not available for free:** Synergy play-type data (exact PnR / iso / post-up / spot-up frequencies) and player tracking. These have to be built as **proxies** from PBP (§4).

## 3. Four layers, kept separate

For each dimension, the framework stores up to four separate quantities. This keeps "what a team does" apart from "how good it is at it":

| Layer | Question | Example (rim attack) |
|---|---|---|
| **Behavior / Tendency** | What do they try to do? | Share of FGA at the rim |
| **Execution** | How well do they do it, relative to expectation? | Rim FG% above expected, after adjusting for opponent rim protection |
| **Personnel capability** | Is the roster built for it? | Minutes-weighted height and dunk rate of rotation players; number of rotation players with high rim rates |
| **Context response** | Does it change by opponent or situation? | Rim rate vs. strong rim-protecting opponents compared with vs. weak ones; changes in the last N games |

**Style = Behavior + Personnel.** Execution feeds quality and matchup models. Context response shows how adaptable a team is.

## 4. Dimension catalog

About 60 raw features grouped into 12 families. ★ marks features that need play-by-play (not available from box scores). *Proxy* marks indirect estimates that stand in for data we can't get.

**A. Pace & possession style**
- Adjusted tempo; ★ average offensive possession length; ★ defensive possession length allowed (makes opponents grind vs. speeds them up)
- ★ Share of shots in the first 10s of a possession (transition proxy), split by trigger: after a live-ball turnover, after a defensive rebound, after a make
- ★ Late-clock shot share (last 5s of shot clock): an isolation/broken-play proxy

**B. Shot profile (offense)**
- ★ Rim / short mid (4–14 ft) / long mid / corner 3 / above-break 3 attempt shares (from coordinates, 2015+; shot-text distance before that)
- 3PA rate, FTA rate, dunk rate, tip/putback rate

**C. Shot creation & ball movement**
- Assisted share of made shots, split for rim, mid, and 3 ★
- ★ *Proxy, self-creation:* share of unassisted pullups, step-backs, and turnarounds
- ★ *Proxy, PnR-heaviness:* assisted rim attempts and lobs/dunks with a guard assister, assisted from a guard to a big within 4 ft; and unassisted guard pullup 2s
- ★ *Proxy, post-up:* unassisted hooks, turnarounds, and post shots by bigs
- Assist rate, assist-to-turnover ratio

**D. Usage structure / star dependence**
- Herfindahl index of usage over rotation players; top-1 and top-2 usage share
- ★ Offensive efficiency with the star on the floor vs. off (from substitution-derived stints, shrunk)
- Size of the scoring "core": number of players above 20% usage with ORtg above 105

**E. Rebounding philosophy**
- OR% (offensive crash) and DR%
- ★ *Proxy for "get back":* opponent transition shot share after our missed shots. A team that crashes the glass but gives up few transition shots after its own misses is executing "crash and still get back"
- Team rebounding by guards vs. bigs (who does the rebounding)

**F. Defensive pressure / disruption**
- Opponent TO%, steal rate, ★ live-ball TO share of forced turnovers (press/gamble proxy), ★ backcourt and 10-second violations
- Foul rate on defense, ★ share of fouls in the backcourt or early clock (press proxy)

**G. Defensive shot-allowance shape (scheme proxy)**
- Opponent 3PA rate, rim rate, and mid-range rate allowed; opponent assisted share allowed
- *Proxy, zone vs. man:* zones typically allow more 3PA, more assisted 3s, fewer rim attempts, and fewer opponent ORs from the guards. The cluster of these signals is a noisy but real zone indicator. *Pack-line* teams look like high 3PA allowed but low rim attempts and low opponent assist rate. **This is the least observable family; confidence will be lower and it will be labeled as such.**
- *Proxy, switching:* hard to observe. Weak signal from positional versatility (G below) plus low opponent assisted-rim rate. May be dropped if it doesn't validate.

**H. Rim protection & interior**
- Block rate; ★ opponent rim FG% vs. expected; ★ opponent rim attempt rate
- Minutes-weighted height of the top 2 frontcourt players; whether the team has a true rim protector (a player with ≥8% block rate and ≥50% minutes)

**I. Personnel composition & size**
- Minutes-weighted average height (team, backcourt, frontcourt); effective height (Barttorvik-like)
- Big-centric vs. guard-centric: usage share held by forwards/centers
- **Positional versatility:** variance of player roles in the most-used lineups; share of minutes by players with "wing" roles; ★ how often the most-used lineups have 4+ players who shoot 3s
- Experience (minute-weighted class/age), transfer share, recruiting pedigree (talent, kept separate from style)

**J. Rotation & depth**
- Bench minute share, number of players with >10% of minutes, ★ substitution frequency, ★ lineup stability (share of minutes from the top 5 lineups)
- Starter minutes in close games vs. blowouts (shortening the bench)

**K. Foul game**
- FTA rate (offense), fouls drawn by bigs vs. guards, FT% (execution), opponent FTA rate allowed

**L. Tactical adaptability (context response)**
- Variance of the team's game-level style vector across games, after controlling for opponent style. High variance = adaptable or inconsistent.
- Style shift vs. specific opponent types (e.g., does a team shoot more 3s against strong rim protectors?)
- Change points: rolling 10-game style vs. season-long style (injuries, rotation changes, mid-season scheme changes)

## 5. Statistical pipeline

```
ESPN PBP / box  ─┐
Barttorvik       ├─► game-level team features (per possession, per FGA, per minute)
Rosters/heights ─┘          │
                            ▼
      (1) Opponent adjustment: for each rate feature, fit
          feature_ij ~ team_i(off) + opp_j(def) + home/neutral  (ridge / mixed model, like adj. efficiency)
          → "team does X" separated from "opponents let teams do X"
                            ▼
      (2) Hierarchical shrinkage: empirical-Bayes (beta-binomial for rates, normal-normal for others)
          toward a conference/prior-season prior, weighted by attempts. Keep posterior SD = uncertainty.
          Preseason/early season: prior = last season's style × returning-minutes share + coach history.
                            ▼
      (3) Quality removal: residualize each feature on adjusted O/D efficiency
          → style features ⟂ quality
                            ▼
      (4) Latent factors: varimax-rotated factor analysis (or sparse PCA) on ~60 adjusted features,
          fit on ~10 seasons of team-seasons (≈3,600) for stability. Target 8–12 named factors.
          Separate offensive and defensive factor blocks for readability.
                            ▼
      (5) Archetypes: soft clustering (Gaussian mixture / archetypal analysis) in factor space
          → each team gets membership weights, e.g., 0.6 "Rim-Pressure Bully" + 0.3 "Grind-it-out"
                            ▼
      (6) Interpretation layer (below)
```

Notes:
- **Time:** compute both season-to-date and exponentially weighted (half-life ~8 games) versions so recent changes show up; flag changes larger than 1.5 posterior SD.
- **Player-level path:** player style vectors (shot diet, creation, rebounding, defense) are computed separately and combined using expected minutes. This is what makes injuries matter later: drop a player, and the team's personnel style and talent are recomputed.
- **Validation:** (a) test-retest stability, first half vs. second half of the season; (b) year-to-year stability for teams that keep the same coach vs. teams that change coach (coach-driven styles should persist under the same coach); (c) a sanity check against known identities (Virginia pack-line, Houston crash-and-pressure, Syracuse zone, etc.); (d) **does style × style predict residual margin out of sample?** This is the real test, and it belongs to step 2.

## 6. Interpretation layer (the output)

Each factor gets a name, a plain-English description, and the features behind it, shown as a bipolar axis such as *"Three-Point Bombers ⟷ Mid-Range Craftsmen."* Each team gets a **team identity card**:

*Illustrative mock-up. These numbers are invented to show the format, not real output.*

```
HOUSTON — "Physical Disruptor"  (membership 0.71)  ·  secondary: "Glass Crashers" (0.22)
Confidence: High (31 games, stable vs. last season, same coach)

Signature traits (percentile, after quality is removed)
  ▲ Offensive rebounding crash     96th  ±4
  ▲ Live-ball turnover pressure    94th  ±5
  ▲ Physical size / frontcourt     88th
  ▼ Pace                           12th
Evidence: OR% 38.1 (adj), opp. live-ball TO 13.2%, 4.1 transition shots allowed/game after misses …
Strengths:      second-chance points; forces rushed late-clock offense
Vulnerabilities: gives up open corner 3s when pressure is broken; low FT%
Matchup notes:   Favorable vs. low-TO-security guard-centric teams; risk vs. 5-out
                 shooting teams with good ball handlers (style × style effect, est. later)
Recent change:   none significant
```

The website will show: a style map (2-D projection with archetype regions), team cards, a "compare two teams" view showing where the styles clash, and factor leaderboards.

Strengths, vulnerabilities, and matchup notes start out **rule-based** (driven by factor percentiles plus execution scores). In step 2 they are replaced by **learned** style × style effects.

## 7. Proof-of-concept result (2025-26, Barttorvik data only)

`research/poc_style_factors_2026.py`: 19 crude features from team four factors and aggregated player data, quality residualized out, varimax factor analysis with 6 factors on 365 teams. Readable factors appeared without any guidance:

| Factor | Loads on | Reading |
|---|---|---|
| F0 | 3PA rate +0.91, mid-range rate −0.90 | **Threes ⟷ Mid-range** shot diet |
| F1 | rim rate −1.00, mid +0.42, FTR −0.35 | **Rim pressure.** Houston, Texas Tech, and Cincinnati land at the *low*-rim end, which is surprising and is a reason to distrust crude inputs. It needs checking against PBP shot locations. |
| F2 | bench share −0.99, usage concentration +0.83 | **Star-driven/short bench ⟷ Deep/egalitarian** |
| F3 | opp 3PA rate +0.70, opp assist rate +0.86 | **Defense that concedes assisted perimeter looks:** a zone / pack-line signature |
| F4 | TO% +0.87, height +0.34, OR% +0.32 | **Big and sloppy ⟷ small and secure** |
| F5 | opp TO% +0.81, opp FTR +0.44, height −0.32 | **Pressure defense** (McNeese, Tarleton, High Point: known pressure teams) |

GMM BIC increased steadily from k=3 to k=12, which supports *continuous dimensions plus soft archetypes* over hard clusters. Caveats: the Barttorvik four-factors CSV parsed with a column-count warning, and rates are not opponent-adjusted. Treat this as evidence that the approach works, not as results. With play-by-play features (transition, creation, assisted splits, shot locations, lineups) the factor space should get much richer.

## 8. Build plan for step 1

1. `ingest/`: ESPN scraper (schedule → summaries, cached as parquet, incremental daily), Barttorvik pulls, team-name crosswalk.
2. `features/`: PBP parser (possessions, shot zones, assisted flags, transition timing, stints/lineups) → game-level features.
3. `style/`: opponent adjustment → shrinkage → quality residualization → factor model → archetypes → identity cards (JSON).
4. `site/`: static GitHub Pages site reading the JSON (style map, team cards, compare view).
5. GitHub Action: daily refresh.

Backfill cost: about 5,800 games per season × 1 request each. 10 seasons is ~60k requests, a few hours at a polite rate, done once.

## 9. Open decisions **[DECIDE]**

1. **History depth for fitting the factor model.** Option (a): 2015+ (shot coordinates, ~11 seasons). Option (b): 2010+ (more data; shot location from text only before 2015). Recommend **(a)**.
2. **Granularity of "identity."** Option (a): continuous factors + soft archetypes (recommended). Option (b): force a hard single label per team.
3. **Archetype naming.** Option (a): I propose names from the loadings and you approve or rename. Option (b): purely data-driven labels ("Style 3").
4. **Separate offense and defense identities?** For example, "Five-Out Spacing offense + Pressure defense" rather than one combined label. Recommend **yes**: matchups are offense-vs-defense anyway.
5. **Scope of step 1's web page.** Ship the style explorer as the first version of the GH Pages site now, or keep the site until the prediction model exists. Recommend **ship now**.
