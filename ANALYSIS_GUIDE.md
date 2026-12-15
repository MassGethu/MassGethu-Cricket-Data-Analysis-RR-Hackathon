# Analysis guide: SupeRR Selector Season 2

A beginner's guide to how data analysis works, followed by a roadmap for this project.
Based on the Round 1 problem statement and the supplied data files.

---

## Part 1: How data analysis works

### The basic loop
Almost every analysis follows the same five steps:

1. **Frame the question.** Turn a vague goal ("who's good under pressure?") into something you can measure ("whose strike rate rises most, compared with their own normal, when the required rate is above X?").
2. **Get to know the data.** What does one row represent? What's missing? What looks wrong? This step is called *EDA* (exploratory data analysis).
3. **Build the measure.** Define your metrics and calculate them.
4. **Test whether it holds up.** Could the result be luck? Does it hold across seasons? Does it match common sense?
5. **Communicate.** Tables, charts and a clear story of why you made each choice.

Beginners usually rush steps 1 and 2 and spend all their time on step 3. Experienced analysts do the opposite.

### Six ideas that will matter most here
- **Compare a player with their own normal.** Scoring 40 runs under pressure means little on its own. What matters is how much better or worse a player does under pressure than in ordinary situations. The competition asks for performance "compared with their usual performance levels".
- **Small samples lie.** A batter who faced 12 pressure balls and hit 30 runs looks like a genius, but it's mostly luck. Every ranking needs a minimum sample size, plus some way of pulling extreme small-sample results back toward the average. That technique is called *shrinkage*; the `statistical-analysis` skill covers it.
- **Regression to the mean.** Extreme results tend to drift back toward average next time, so this season's top performer will often be ordinary next season. Checking whether a player stays good across seasons is how you prove *reliability* rather than luck.
- **Context and confounders.** Death-over pressure looks different for a finisher than for an opener. Bowling at the death is expensive for everyone. Compare like with like (same phase, same role), or account for those differences explicitly.
- **Every choice is an assumption, so write it down.** For example: "pressure = required rate above 10" or "minimum 100 balls". Judges reward transparency, and the `analysis-assumptions-log` skill exists for exactly this.
- **Check before you believe.** If a famous finisher ranks last, either you've found something interesting or you have a bug. It's usually a bug, so check.

### Working with Claude as a beginner
- **Ask "why" constantly.** "Explain what this number means", "why did you choose this threshold?", "what would change if we used X instead?" You'll learn faster, and you need to understand everything to write the report.
- **Go one step at a time.** Ask for one piece, look at the output, then ask for the next. Avoid "do the whole thing".
- **Make the decisions yourself.** Claude can lay out options, but the definition of pressure is the core of your entry. It should be your reasoning, which Claude then helps you test.
- **Keep the work saved as files.** Scripts or notebooks in the project folder can be re-run, which matters because the report must be reproducible.

---

## Part 2: This project specifically

### What you're being judged on
- **Two top-10 lists**, one for batters and one for bowlers, selected from dropdowns on Unstop.
- **A methodology report** covering five things:
  - your pressure definition and why
  - your metrics, baselines and scoring logic
  - fair comparisons: sample sizes, eligibility, and how you combine IPL and T20I data
  - evidence for your top 10: tables and charts
  - reliability and limitations

The rule that matters most: rankings must come from **the supplied data**, "not reputation alone". So the provided CSVs are your foundation. Treat cricket-mcp and the IPL reference repo as tools for cross-checking and learning, not as data sources for your rankings.

### What's in your data
- About **880 matches and 200,000 deliveries**, IPL plus T20Is, from 2022 onward.
- Each delivery row already includes the striker, the bowler, runs, wickets, pace or spin, line and stroke type.
- `matches.csv` has the stage and a knock-out flag, revised targets for rain-affected games, and the result.
- `playing_eleven.csv` includes impact-player flags.
- You'll need to *compute* the match situation for each ball yourself: score so far, wickets down, balls left, required rate.

### Suggested roadmap
Each phase is about one chat session's worth of work.

**Phase 1: Understand the data** (`programmatic-eda`)
Check how the files link together, missing values and odd rows (rain-shortened matches, super overs, retired-hurt dismissals). See how many players have enough balls to be worth ranking.

**Phase 2: Rebuild the match situation for every ball**
For each delivery, calculate the running score, wickets, balls remaining, target, required rate and phase. This is the most technical part, and the one most likely to hide bugs, so check it against a few real scorecards.

**Phase 3: Define pressure** (the heart of your entry)
- **Start simple:** pressure is a chase where the required rate is high and wickets are falling. For bowlers, it's defending in the death overs of a close game.
- **Then improve it:** build a 0–100 pressure score from several factors, or use a *win-probability* model. That model estimates each team's chance of winning at every ball, and pressure becomes how much each ball can swing the result.
- **Show the definition works:** for example, chart how outcomes such as dot balls and wickets change as the pressure score rises.
- Log every choice in your assumptions log.

**Phase 4: Measure performance against each player's baseline**
- **Batting:** strike rate, dismissal rate and boundary percentage, each under pressure compared with the player's normal.
- **Bowling:** economy, wicket rate and dot-ball percentage, compared the same way.
- Compare against *expected* performance for that phase, so a death-overs specialist isn't punished for bowling at the death.
- Set eligibility rules, such as a minimum number of pressure balls.

**Phase 5: Make it reliable** (`statistical-analysis`)
- Apply shrinkage so small samples can't top the list.
- Add *confidence intervals* (a range of likely true values). Bootstrapping, which re-calculates the result many times on resampled data, is the usual way to get them.
- Check consistency: is the player good under pressure across many matches and seasons, or because of two great innings?
- Decide how to weight IPL against T20I data, since the opposition strength differs.

**Phase 6: Sanity check and rank**
Look at the lists. Do any names seem surprising? Investigate each one. Check that the rankings hold if you nudge your thresholds (a *sensitivity analysis*). Run the `analysis-qa-checklist` skill.

**Phase 7: Write the report** (`pdf`/`pptx` skills, `data:create-viz`)
Follow the five required sections as your headings. Include charts, a ranking table with confidence intervals, and an honest limitations section. Make sure the player names match the Unstop dropdowns exactly.

### Mistakes to avoid
- Ranking by raw totals, so high-volume players win by default.
- Ignoring the baseline. The task is pressure performance *relative to normal*.
- Thresholds chosen after seeing the results so a favourite player ranks well. Judges can spot this.
- Letting famous names override your data. If the model says an unknown player is #3, you either defend it or explain why the model is wrong.
- Forgetting bowlers. Many entries polish the batting side and rush the bowling side.

---

## Part 3: Recommended methodology

There's no single "official" method for cricket, but sports analytics already has a well-tested approach that fits this problem closely. Two concepts that baseball analysts formalised, and cricket analysts have since adopted, form its core: leverage and "above expected".

### a) Define pressure as leverage, using a win-probability model
- Train a model that estimates the batting team's chance of winning from the match situation on every ball: runs needed, balls left, wickets in hand, innings, venue.
- A ball's **leverage** is how much its outcome could swing that win probability. A dot ball when 30 are needed off 12 swings the match a lot. A dot ball at 180/2 after 15 overs barely matters.
- This gives a pressure definition that's objective, works for both batting and bowling, and answers "why is your definition meaningful?" directly: pressure is the moments where the result is actually at stake.

### b) Measure performance as "above expected"
- For each ball, estimate what an average player would be expected to produce in that exact situation (phase, required rate, wickets, pace or spin).
- A player's score is **actual minus expected**: runs above expected for batters, runs saved or wickets above expected for bowlers.
- This removes the unfairness between roles automatically. Death bowlers aren't punished for conceding more, and openers aren't compared directly with finishers.

### c) Compare high-pressure moments with each player's normal
Each player's *pressure rating* is their above-expected performance on high-leverage balls compared with low-leverage balls. That's what the brief asks for: performance under pressure relative to usual levels.

### d) Make it reliable with three standard techniques
- **Shrinkage** (empirical Bayes) pulls small samples toward the average, so a player with 40 pressure balls can't top the list on luck.
- **Bootstrap confidence intervals** give each player's rating a likely range, which goes in the evidence tables.
- **Consistency checks:** is the rating stable across seasons, or when the data is split in half? The brief explicitly asks how you checked this.

### How the method maps onto the report

| Report section | Step that answers it |
|---|---|
| Pressure definition | (a) leverage |
| Performance measurement | (b) above expected |
| Pressure vs normal | (c) |
| Fair comparisons | (b), (d), eligibility rules |
| Reliability and limitations | (d) |

**Build simple first.** Make a basic version end to end, for example a rule-based pressure flag and strike-rate differences, so you have a complete top 10 within a day or two. Then upgrade one piece at a time to the full method. You always have a working answer, and the simple version becomes a useful comparison in the report.

---

## Part 4: Dashboards and charts

- **Phases 1–4:** you need quick charts as you go, not a dashboard. Ask for things like "show me a chart of strike rate by pressure level".
- **Phases 5–6 (worth it here):** once the method works, a small **local** dashboard is useful. Sliders could change the pressure threshold, minimum balls or IPL vs T20I weighting, and you'd watch the top 10 reorder live. That's your sensitivity analysis, and it shows which picks are solid and which are fragile. The `data:build-dashboard` skill makes it as a single HTML file you open in your browser.
- **Final report:** fixed, polished charts.

Keep any dashboard as a local file, because it contains the competition data. Don't publish it online.

---

## Part 5: Working with Claude, skills and models

### Skills aren't models
Skills are **instructions and reference knowledge** that make Claude work more like an expert: which statistical test to use, how to profile data, what to check before presenting. They don't calculate anything themselves.

The actual work happens in **Python code that Claude writes and runs** on your Mac, using the environments already installed:

| Environment | Contains | Use it for |
|---|---|---|
| `.venv` | scikit-learn, pandas, duckdb, polars | Data prep and ML (win-probability and expected-runs models) |
| `.venv-statistics` | pingouin, statsmodels, pymc | Statistical tests, shrinkage, Bayesian models, confidence intervals |

When you need an ML model, ask for it. For example: "build a win-probability model with scikit-learn". Claude loads the `scikit-learn` skill, writes the code, trains the model, checks its accuracy and shows you the results. You don't need to write code yourself, but you should understand what each step does.

### Who does what

| You decide | Claude does |
|---|---|
| What "pressure" means and why | Writes and runs all the code |
| Thresholds and eligibility rules (after seeing the options) | Explains outputs in plain language |
| Whether a result makes cricket sense | Suggests options, with their trade-offs |
| The final top 10 and how it's presented | Checks for bugs, leakage and small-sample problems |
| | Keeps the assumptions log and builds the charts and report |

### How to phrase requests
Good requests have **one goal, a reason, and a check**:

> "Build a ball-by-ball match-state table from ball_by_ball.csv and matches.csv. Save it as a script in `analysis/`. Then verify it against 3 real matches and show me the comparison."

> "Train a win-probability model with scikit-learn on the match-state table. Explain which features you used and why, and show me how well it's calibrated."

> "Give me three options for the minimum-balls threshold, with what each does to the batting top 10. Don't pick one. I'll decide."

> "I don't understand shrinkage. Explain it using one real player from our data."

### Habits that help
- **Ask for scripts saved in the project**, such as an `analysis/` folder, rather than one-off code. The method has to be reproducible, and you can re-run everything if you change a choice.
- **End each session with:** "Update the assumptions log and summarise what we decided today." That becomes the skeleton of the methodology report.
- **When a result surprises you, say so.** "Why is X ranked so low?" is one of the most useful questions you can ask.

---

## How to open a new chat
Open it in the `RR Data Pack` folder and start with something like:

> "I'm a beginner. Read the problem statement PDF, TOOLKIT_SETUP.md and ANALYSIS_GUIDE.md, then let's do Phase 1: profile the data with the programmatic-eda skill. Explain each finding in plain language, and start an assumptions log."

Then work through the phases one at a time, asking "why?" as often as you need. The data is small enough (200,000 rows) that everything runs quickly on your laptop. Keep it private: nothing in this workflow needs to upload it anywhere.
