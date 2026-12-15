# Review brief: opponent-strength adjustment (SupeRR Selector S2)

I'm a beginner analyst ranking the top 10 T20 batters and bowlers who perform best under pressure (organiser: judged on how we define pressure and on the methodology). Deadline **18 Nov 2026, 11:59 PM IST (today)**. Please **verify one new step** and tell me whether it should become the ranking score. Explain in plain language with short tables.

## Rules (must follow)
- Data is private: never upload, paste into web tools or send it anywhere; don't commit to git. Web searches: player names only.
- Python: `.venv/bin/python` (pandas, scikit-learn, scipy); `.venv-statistics/bin/python` for statsmodels/pymc.
- **Do not edit or overwrite existing scripts or outputs.** Put new scripts in `analysis/c_01_*.py`, `c_02_*.py`… and outputs in `outputs/codex/`. Write your findings to `outputs/codex/OPPONENT_REVIEW.md`.
- I make the decisions: give 2–3 options with trade-offs, numbers you ran, and a recommendation.

## Background (read these first)
- Decision log: `analysis/ASSUMPTIONS_LOG.md` (see rows P19b, P14e, P22b, P24, P25, P25b, T24–T29).
- Ranking score so far, **F with rules**: for each player-match, sum over his balls of `100 × WPA × min(pressure weight, 15) / leverage` (win-probability added, with our pressure rules applied without double-counting leverage), averaged per match. Batters: balls faced. Bowlers: balls bowled, sign flipped. Regular innings only, usable balls, **no-result matches excluded**, super overs shown separately. Bowlers' final score = 90% z(F) + 10% z(bounce-back) (`analysis/p6_02_bounce.py`).
- Pool: main list = 250+ balls, active 2025/26; IPL retirees excluded (Ashwin, Russell, Mohit Sharma, Dhoni, Faf du Plessis); all countries included (`outputs/phase5/availability.csv`, column `exclude`). Watch-list = 100–249 balls, 10+ matches.
- Key code: `analysis/p5_03_wpa_rules.py` (`balls()`, `per_match()`), `analysis/p6_01_final_tables.py`, `analysis/p6_05_shortlist.py`.

## The step to verify: `analysis/p6_06_opponent.py`
Problem: F judges each ball against the match situation only, so hitting Bumrah earns the same credit as hitting a weak associate bowler.
Method: ridge regression on every usable regular-innings ball (all players in the data, not just eligible ones):
- batting side: `y = 100·WPA·boost_bat ~ batter one-hot + bowler one-hot`
- bowling side: `y = −100·WPA·boost_bowl ~ bowler one-hot + batter one-hot`
- alpha chosen from [30, 100, 300, 1000, 3000] by 5-fold GroupKFold on match (chose 300 for both).
- **opponent-adjusted F = F − (sum of opponents' coefficients over the player's balls) / matches**, i.e. F + average opponent strength faced per match.
Outputs: `outputs/final/opponent_adjusted_{batters,bowlers}.csv`, `outputs/final/12_opponent.md`.

Results so far: batters barely change (rank agreement 1.00, top 10 10/10, top 30 29/30; opponent-strength spread +0.24 to +0.62 F/match). Bowlers change more (agreement 0.95, top 10 7/10, top 30 25/30; spread +0.64 to +2.81): IPL bowlers gain (e.g. Ishant Sharma 40→23, Chahal 57→37), associate/Bangladesh-heavy bowlers drop (Hasan Mahmud 27→47, Saim Ayub 16→29, Junaid Siddique 22→38). Adjusted bowler top 10: Muqeem, Hazlewood, Mohsin Khan, Ehsan Khan, Narine, Haider Ali, Bosch, Abrar Ahmed, Mark Wood, Bumrah.

## Please check
1. **Correctness:** does the code do what's described? Signs (positive `opp_strength_faced` = tougher opponents), the bowling-side sign, filters (no-results, usable, innings ≤ 2), that the per-match F in this script matches `outputs/final/*_pick_table.csv` F, and that IPL-retiree exclusion and the pool are right.
2. **Is the model sound?** Intercept handling and what "average opponent" means; whether alpha 300 shrinks enough or too much (the CV curve is flat); whether one ridge penalty for both own and opponent blocks is right; whether opponent effects should be estimated **jointly** with own effects (current) or from separate/leave-one-out fits; any leakage from a player's own balls into his opponents' estimates.
3. **Connectivity:** associate players (UAE, Hong Kong, Netherlands, Ireland…) rarely face IPL players. How reliable are their strength estimates? Quantify (e.g. how many balls link each associate team to full-member/IPL players) and say how much this affects Ehsan Khan, Haider Ali, Junaid Siddique, Muqeem.
4. **Repeatability (most important, not yet done):** test the opponent-adjusted score the same way we tested F: 200 random 50/50 match splits per player (Spearman-Brown), early vs late, and pre-2025 score predicting 2025–26 F. Refit the opponent model **inside each half** (no leakage). Compare with plain F (bowlers' plain F random-split reliability ≈ 0.39; batters ≈ 0.39–0.44).
5. **Alternatives worth comparing** (pick the 1–2 most useful): opponent strength from runs-above-expected (`outputs/phase4/ball_values.csv`, `val_bat`/`val_bowl`) instead of WPA; team-level opponent strength instead of player-level; a simple competition/opposition-tier adjustment; adjusting only bowlers.
6. **Recommendation:** should opponent-adjusted F replace F as the headline (for both roles, bowlers only, or neither / column only)? How should it be combined with the 10% bounce-back for bowlers? Which top-10/top-30 names change under your recommendation?
7. Anything else you notice that could change the top 30 of either list.

Start by stating your plan in a few lines, then run the checks one at a time.
