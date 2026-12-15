# Who performs under pressure?

My record of **SupeRR Selector Season 2, Round 1**: rank the 10 T20 batters and 10 T20 bowlers who perform best under pressure, using the supplied ball-by-ball data.

## Approach

1. **Match state.** Rebuild the situation before every ball: score, wickets, balls left, target and required rate.
2. **Pressure.** A ball is under pressure in proportion to how much it can change who wins (its *leverage*, from a win-probability model). Extra rules cover knockouts, debuts and powerplay dot-ball build-ups, and one ball is capped at 15 times an ordinary ball.
3. **Performance.** The **F score**: the win probability a player adds per match, weighted by those pressure rules.
4. **Sample size.** Scores are shrunk towards the average when there is little evidence. Batters use the last four years at half strength; bowlers use all years at full strength, plus 10% for bouncing back after conceding a boundary.

The data is IPL and T20 Internationals from 2022 to 2026 plus two A-team events: 201,018 deliveries in 867 matches, including 19 super-over balls recovered from Cricsheet. Outside data was used for checks, not to rank players.

## Final top 10s

| Rank | Batters | Bowlers |
|---|---|---|
| 1 | Vaibhav Sooryavanshi | Rashid Khan |
| 2 | Ashutosh Sharma | Sunil Narine |
| 3 | Virat Kohli | Mujeeb Ur Rahman |
| 4 | Heinrich Klaasen | Jasprit Bumrah |
| 5 | Shreyas Iyer | Axar Patel |
| 6 | Abhishek Sharma | Kuldeep Yadav |
| 7 | Sai Sudharsan | Nathan Ellis * |
| 8 | Phil Salt | Josh Hazlewood |
| 9 | Suryakumar Yadav | Varun Chakravarthy |
| 10 | Tim David | Abrar Ahmed * |

\* Judgment picks, replacing higher-scored bowlers after the final checks.

## What I learned

- Doing *better than your own normal* under pressure did not repeat from one set of matches to another, so the ranking uses performance in pressure situations, not the gap to normal.
- F was the most repeatable of the nine ranking methods tested, but only moderately (split-half about 0.38 for batters and 0.39 for bowlers).
- Treat the ranks as uncertain: good T20 rankings move a lot between samples.

## Repository layout

| Path | Contents |
|---|---|
| `analysis/p1_*` to `p6_*` | Data checks, match state, pressure, ball value, ratings, final tables |
| `analysis/p7_*` to `p9_*` | Excel export, dashboard, report and images |
| `analysis/x*` | External data: linking, super overs, other leagues, auction availability |
| `analysis/c_*`, `analysis/r_*` | Review checks and follow-up analysis |
| `analysis/ASSUMPTIONS_LOG.md` | Assumptions, decisions and tests, with reasons |
| `ANALYSIS_GUIDE.md` | How the analysis was planned |

## What is not included

The competition CSVs, the problem statement and all generated outputs are left out, so the scripts **will not run from a fresh clone**. They expect the six supplied CSVs in the project root and write to `outputs/`.
