# Independent review brief: SupeRR Selector S2 pressure rankings

You are reviewing an analysis that is nearly finished. I (the analyst) am a beginner in data analysis; I made every judgment call below with an earlier assistant. I want you to (1) check every rule and decision with fresh eyes, (2) settle the points we were unsure about, and (3) **look for things we missed**: new tests, better methods, hidden problems or extra findings. Do not just validate.

**Deadline: 18 Nov 2026, 11:59 PM IST (today).** Prioritise what could change the **top 40** of either list (our shortlist pool; the final top 10 is picked from it) or weaken the report. Judge every check at top 40, not just top 10.

---

## 0. Working rules (must follow)

- **Data is private.** Never upload it, paste it into web tools, send it to any external service, or commit it to git. Web searches may use player names only.
- Python: `.venv/bin/python` for data work and ML (pandas, duckdb, scikit-learn); `.venv-statistics/bin/python` for statistics (pingouin, statsmodels, pymc).
- Everything must be re-runnable. Put your new scripts in `analysis/` named `r_01_*.py`, `r_02_*.py`... and outputs in `outputs/review/`. **Do not edit or overwrite existing scripts or outputs.** Do not commit.
- **I make the judgment calls.** When you think a decision should change, give me 2–3 options with trade-offs and a recommendation, backed by numbers you ran, then wait for my answer. Never change a decision on your own.
- Work one step at a time; show output, explain it in plain language (I'm learning), flag anything surprising instead of quietly working around it.
- Write your findings to `outputs/review/ASTRA_REVIEW.md` as you go: for each item, verdict (agree / disagree / unsure), the evidence, and what you'd do.
- Explain in plain language with short tables; no jargon without a one-line explanation.

## 1. The task (from the organiser)

Organiser email (latest, overrides earlier wording):
- Identify the **top 10 batters** and **top 10 bowlers** who **perform best under pressure**.
- "You're **not** recommending players for Rajasthan Royals to retain or pick at the auction."
- Judged on: how YOU define pressure, how you evaluate performance in high-pressure situations, and the methodology used to arrive at the lists. "What matters most is your thought process, the rationale behind your decisions, and how you arrived at your final rankings."
- Format is free: PPT, PDF report or interactive dashboard.

Earlier sources: the brief PDF says rankings must be "supported by analysis of the supplied data", and compares pressure performance "with their usual performance levels" and asks who delivers "most consistently when it matters". The Unstop page talked about the IPL 2027 auction and said the data "can be combined with relevant publicly available information". The email now says it's not about the auction.

## 2. Where everything is

- Supplied data (project root): `ball_by_ball.csv` (~201k balls, has `stroke`, `delivery_style`, `pace_or_spin`, `batting_order`, dismissal type), `matches.csv`, `competitions.csv`, `teams.csv`, `playing_eleven.csv`, `competition_team_player_mapping.csv`. IPL 2022–2026 + T20Is 2022–2026 + 2 A-team events. **No ICC T20 World Cups**; T20I knockouts are only Asia Cups; 20 of 25 knockouts are IPL playoffs.
- **Full decision log: `analysis/ASSUMPTIONS_LOG.md`** (read it first; IDs below refer to it).
- `ANALYSIS_GUIDE.md`, `TOOLKIT_SETUP.md` in the root.
- Pipeline (supplied data; `analysis/common.py` has loaders; `RR_DATA=combined` switches to a version with external leagues, now NOT used for rankings):

| Script | Output | What it does |
|---|---|---|
| `p1_01..05_*.py` | `outputs/phase1/` | Data checks (scoring rules D1–D17, gaps G1–G4) |
| `p2_01_match_state.py` | `outputs/phase2/match_state.csv` | State before every ball: score, wickets, balls left (revised for rain), target, RRR, phase, flags |
| `p3_01_pressure_candidates.py` | `outputs/pressure/` | Tested 16 candidate pressure situations, within-player |
| `p3_02_win_probability.py` | `outputs/phase3/wp_leverage.csv` | Win probability (WASP-style backwards model + calibration), WPA and leverage per ball |
| `p3_03_pressure_weights.py` | `outputs/phase3/pressure_weights.csv` | Pressure weight per ball (`li`, `pw_bat`, `pw_bowl`, rule flags) |
| `p4_01_player_value.py` | `outputs/phase4/ball_values.csv`, `batters.csv`, `bowlers.csv` | Expected outcomes, ball value in runs, per-player normal/pressure/delta |
| `p5_01_ratings.py` | `outputs/phase5/main_*.csv`, `watch_*.csv` | Eligibility lists + empirical-Bayes shrinkage (score part is BROKEN, see 5) |
| `p5_02_ranking_options.py` | `outputs/phase5/02_ranking_options.md` | Methods A–I compared |
| `p5_03_wpa_rules.py` | `03_wpa_rules.md` | F with rules; blends; D and I tests; top 20/30/40 overlap |
| `p5_04_reliability_tests.py` | `04_reliability_tests.md` | Five reliability tests |
| `p5_05_innings_balance.py` | `05_innings_balance.md` | First innings vs chase, innings-balanced F |
| `p5_06_clarity.py` | `06_clarity.md` | "Clarity under pressure" markers |
| `x1..x4_*.py` | `outputs/external/`, `outputs/phase5/availability.csv` | External checks (debut dates, super overs, leagues, retentions/retirements/country) |

## 3. Every decision so far (please challenge each)

### Data handling
- D1–D17 scoring rules (log), e.g. `other` extras = no-ball; revised overs stored in balls; retired hurt ≠ wicket. Validated against Cricsheet scorecards.
- **P1/P1b** A-team balls used only for "new" players (<10 IPL+T20I matches).
- **P2** super overs = maximum pressure (T8: leverage = 99th percentile, 4.4, not the single max ~36). 3 tied matches lack super-over balls; 2 recovered from Cricsheet (E2).
- **P3** no-result matches: baselines only. **P4** rain games kept with revised balls/target.
- **P9/P9b** chases where the stored target is the final DLS par (48610 + 15 league chases): excluded from pressure, kept for baselines.
- **P6** external data validation only; exceptions E1 true debut dates, E2 super overs. **P18/P18b** league data tried as extra ratings data: data-driven league weights failed (T19), so league data is NOT in the ratings. **P18c** league "extraordinary clutch moments" (top 1% WPA league matches since Nov 2023) = evidence column / tie-break only.

### Defining pressure
- **Win probability (T6, T9):** situation only (runs, wickets, balls left, target; no team strength/venue). Ball-outcome model + backwards pass, temperature-calibrated per innings.
- **Leverage (LI)** = expected swing in win probability on that ball, mean 1. **P10: raw leverage** (first innings averages 0.73 vs chase 1.29; analyst: chases genuinely carry more pressure and early overs little, even in knockouts).
- **P7** situations shortlist (chase RRR ≥ 10, close finish, new batter after collapse, close 19th over, super overs, knockouts, true debut); rejected situations with ~0 within-player effect (form, spot at risk, captaincy, over number alone).
- **P8** over number (6th, 16–20) counts only through leverage; phases scale with rain-shortened overs (T3/T4).
- **P11** knockout ×1.5 where LI > 1; debut batter ×1.5 on first 10 balls where LI > 1 (d2; no debut effect for bowlers).
- **P12** powerplay after 6+ team dots: LI floor 1.5 in big chases (start RRR ≥ 10), floor 1.0 elsewhere except low chases (start RRR < 7). The gentle floor is the analyst's cricket judgment; data shows only a small effect.
- **P13** debut bowler smashed in first 3 legal balls → next 3 balls LI ≥ 1.5 (327 balls).
- **P15** pressure weight cap 15 (118 balls).
- **T10** boosts not stacked; floors only raise.

### Measuring performance
- **T12** expected outcome per ball (gradient boosting on innings, balls left, wickets, RRR, competition type, season). **No opposition-strength adjustment** (limitation).
- **T13** ball value in runs = (runs − expected) − wicket cost × (out − P(out)); wicket cost from the backwards model's runs-to-come (uses first-innings scoring for both innings, an approximation).
- **P5/P5b** eligibility: main list 250+ balls and active 2025/26; watch-list 100–249 balls (Emerging = debut 2024+, or Limited-chance veteran), half-strength shrinkage. **P17/P22** exclusions (below).
- **P16** (blend of pressure level and delta) is **superseded**: T20 found delta (pressure minus own normal) is pure noise (true spread ≈ 0, split-half −0.04/−0.06). "Clutch relative to your own normal" is not a repeatable trait here.
- **P19 ranking score:** methods compared (A pressure level, B pressure+normal blend, C high-pressure balls only, D consistency = share of high-pressure matches above expected, E total pressure impact, F win probability added per match, G failure rate, H/I combinations). **Chosen: F with rules** = WPA per match where each ball's WPA × (pressure weight capped at 15 / leverage), so the P11–P15 rules apply without counting leverage twice. A/D/E/G shown as columns and tie-breaks.
- **P14/P14b** bowler bounce-back (value on the rest of the over after conceding a boundary) was to be ~20% of the bowler rating, but its trust is only 0.04 (T20). **P14c open** (below).
- **P22 exclusions (decided):** players retired from the IPL (Ashwin, Russell, Mohit Sharma, Dhoni) and **all Pakistan and Bangladesh players** removed. Country = T20I team in the data, else A-team. Main list after: 143 batters, 159 bowlers. Teams' retained players are NOT removed (email: not about the auction).
- **P23** clarity markers (T23) as shortlist columns + a report section, not in the score.

## 4. Where we were unsure (please give a clear recommendation on each)

1. **Batters: F only vs 70% F + 30% D (consistency).** I chose D+F based on odd/even split-half (D+F 0.43 vs F 0.48). Then T21 showed odd/even flattered D: on 200 random splits F 0.44 vs D+F 0.36 (D alone 0.25); early-vs-late 0.40 vs 0.31; pre-2025 predicting own 2025–26 0.22 vs 0.15. Still undecided. Bowlers: F only (D is noise for bowlers, 0.13).
2. **Which reliability test is right?** Odd/even, random splits, early vs late, predicting the future, or bootstrap top-10 stability (T21). Assistant recommended random splits as main + future prediction as reality check. Note E (total impact) looks best over time but partly measures how often a player plays.
3. **Raw F vs innings-balanced F** (T22). Chase per-match WPA has ~2× the spread of first innings (bat 14.9 vs 7.8), similar averages. Players' chase share is ~50% (middle 80%: 38–60%) and unrelated to F (0.05). Balanced F: same reliability for batters (0.46), better for bowlers (0.39 vs 0.35), top-30 overlap 26–27, but gives chases about half the weight, against my view (P10) that chases carry more pressure. Leaning: keep F, balanced F as a Phase 6 check.
4. **"Per match" denominator**: favours players who face more balls (top order) or bowl 4 overs. Is per-match right, or per-ball / per-innings / role-adjusted?
5. **Shrinkage on F not yet done.** Small-sample and associate players top the bowlers (Ehsan Khan, Hong Kong; Haider Ali, UAE; Junaid Siddique, UAE), and Sooryavanshi/Ashutosh Sharma top batters. Associate T20Is (weaker opposition) may inflate them. How should we shrink, and should opposition/competition strength matter?
6. **P14c bounce-back:** keep up to 20% in F's units, 10%, or shown only? Its reliability is ~0.04.
7. **P22 Pakistan/Bangladesh exclusion** is my choice, but the email says the task is not auction-specific. Is it defensible in the methodology, and how should it be worded?
8. **P12 gentle powerplay floor** and other judgment-based rules: do they hold up, and do they change who is in the top 40?
9. **P20 profile columns** (batters vs pace/spin, overs 11–15 vs 16–20): still to build; are they useful?
10. **"Clutch is mostly luck"**: T20 (delta = noise) + T21 (future prediction only 0.15–0.30) + T23 (pressure changes everyone's behaviour, e.g. +1.1 risky shots per 100 balls, +1.2 full tosses; but only batters' shot-selection shift is a repeatable individual trait, 0.29). Is this conclusion sound, overstated or understated? Can you find any repeatable individual pressure skill we missed (a cricketer told me "pressure affects clarity, not skill")?

## 5. Known bugs / unfinished work

- `p5_01_ratings.py`: z-scoring the near-constant shrunk delta made scores explode; the batting watch-list fills with bowlers who rarely bat (should be batting positions 1–7). Its score is not used; eligibility lists are.
- P17's "public retirement check" was never coded originally (only "active since 2025"), so Russell/Ashwin slipped in; now handled in `x4_auction_availability.py` (`exclude` column).
- Not built yet: final ratings with proper shrinkage on F + rank ranges; shortlist (top 30 + edge players that other methods pull in); P20 profiles; clarity columns; final retirement check on the shortlist; Phase 6 sensitivity (no cap vs cap 12; 250/500 balls; bounce-back weight; supplied vs combined; raw vs balanced F); the report.
- Phase 6 should also check: P12 floors on/off, super-over leverage, knockout boost on/off.

## 6. Current top 40s (F with rules, after P22, before shrinkage)

The final deliverable is still 10 + 10, but the shortlist pool is the top 40 of each list, so check stability and rule effects across all 40. Rank, name (F = win % added per match).

Batters (143 eligible):
1 Vaibhav Sooryavanshi 10.23 · 2 Ashutosh Sharma 8.82 · 3 Sameer Rizvi 5.10 · 4 Heinrich Klaasen 4.90 · 5 Tim David 4.53 · 6 Suryakumar Yadav 4.44 · 7 Sai Sudharsan 3.88 · 8 Abhishek Sharma 3.85 · 9 Phil Salt 3.83 · 10 Reeza Hendricks 3.65 · 11 Shreyas Iyer 3.63 · 12 Rajat Patidar 3.60 · 13 Yashasvi Jaiswal 3.33 · 14 Virat Kohli 3.19 · 15 Shubman Gill 3.10 · 16 Rinku Singh 2.96 · 17 Shashank Singh 2.85 · 18 Jos Buttler 2.72 · 19 Tilak Varma 2.68 · 20 Priyansh Arya 2.66 · 21 Harry Brook 2.56 · 22 Travis Head 2.50 · 23 Muhammad Waseem (UAE) 2.46 · 24 Josh Inglis 2.42 · 25 Naman Dhir 2.31 · 26 Mitchell Marsh 2.30 · 27 Prabhsimran Singh 2.29 · 28 Glenn Maxwell 2.03 · 29 Nitish Reddy 1.80 · 30 Nicholas Pooran 1.80 · 31 Glenn Phillips 1.72 · 32 Cameron Green 1.69 · 33 David Miller 1.67 · 34 Cooper Connolly 1.61 · 35 Tom Banton 1.51 · 36 KL Rahul 1.31 · 37 Rovman Powell 1.14 · 38 Tim Seifert 1.12 · 39 Jonny Bairstow 1.12 · 40 M Shahrukh Khan 1.05

Bowlers (159 eligible):
1 Ehsan Khan (Hong Kong) 6.83 · 2 Haider Ali (UAE, id 28756, not the Pakistani) 6.22 · 3 Josh Hazlewood 5.69 · 4 Mujeeb Ur Rahman 5.30 · 5 Mohsin Khan 5.15 · 6 Corbin Bosch 4.65 · 7 Mark Wood 4.09 · 8 Rashid Khan 3.99 · 9 Jasprit Bumrah 3.97 · 10 Sunil Narine 3.91 · 11 Ottneil Baartman 3.71 · 12 Junaid Siddique (UAE) 3.32 · 13 Benjamin Sears 3.31 · 14 Kuldeep Yadav 3.07 · 15 Varun Chakravarthy 3.04 · 16 Liam Dawson 3.03 · 17 Nathan Ellis 2.95 · 18 Axar Patel 2.77 · 19 Adam Zampa 2.76 · 20 Sikandar Raza 2.66 · 21 Krunal Pandya 2.50 · 22 Wanindu Hasaranga 2.38 · 23 Mitchell Santner 2.28 · 24 Matthew Humphreys (Ireland) 2.23 · 25 Lockie Ferguson 2.18 · 26 Brydon Carse 2.16 · 27 Craig Young (Ireland) 2.15 · 28 Ishant Sharma 2.11 · 29 George Linde 2.04 · 30 Gareth Delany (Ireland) 1.84 · 31 Muhammad Jawadullah (UAE) 1.83 · 32 Jacob Duffy 1.52 · 33 Binura Fernando 1.50 · 34 Michael Bracewell 1.49 · 35 Gudakesh Motie 1.42 · 36 Washington Sundar 1.41 · 37 Blessing Muzarabani 1.35 · 38 Akeal Hosein 1.34 · 39 Sai Kishore 1.24 · 40 Maheesh Theekshana 1.24

- Edges move: 20% blends of other methods and innings-balanced F change ranks ~20–45 most (e.g. Glenn Phillips, Cameron Green, Rovman Powell, Muzarabani move in/out of the top 30).
- Bootstrap: a top-10 player stays top 10 in only ~50% of resamples (Sooryavanshi 93%, Jaiswal 27%, Bumrah 23%). Please also measure how stable top-40 membership is.
- Note how many associate-nation players (UAE, Hong Kong, Ireland) sit in the bowlers' top 40: check whether weaker opposition inflates them.

## 7. What I'd like from you, in order

1. Read `analysis/ASSUMPTIONS_LOG.md` and the scripts above. Confirm the pipeline runs (don't overwrite outputs).
2. Give a short verdict on each decision in section 3 (agree / disagree / unsure + why), noting which could change the top 40.
3. Settle the 10 open points in section 4 with tests you run (new `r_*.py` scripts), each with options + a recommendation for me to decide.
4. **Look for new things**: e.g. opposition/competition strength (associate vs full members), role/batting-position effects, home/away, chasing-vs-defending for bowlers, match importance beyond knockouts, any data quirk we haven't found (the organiser may have planted some), a better way to define or validate pressure, or a better final score.
5. Suggest how the final lists and the report should present uncertainty (rank ranges) so the methodology reads as strong.

Start by telling me your plan in a few lines, then begin step 1.
