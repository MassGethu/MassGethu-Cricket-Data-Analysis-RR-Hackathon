"""Phase 5d: is odd/even split-half the right way to judge a ranking score? Five tests side by side.

Scores tested (main list, after P22 exclusions; F = rule-adjusted WPA per match, see p5_03):
  final  = batters 70% F + 30% D (standardised), bowlers F only   (decision P19)
  F, D (consistency), A (pressure level), E (total pressure impact) for context.

Tests
  T1 odd/even split-half: rank on a player's odd matches vs even matches (what we used so far).
  T2 random split-half: 200 random 50/50 splits of each player's matches; mean and 5-95% range.
     Removes the luck of one particular split.
  T3 early vs late: each player's first half of matches (by date) vs second half. Tests whether the
     score holds over time, not just between interleaved games (form, age, role changes count against it).
  T4 predict the future: score from matches before 2025 vs the player's 2025-26 F (win prob. added).
     The real-world question: does a score from the past pick who delivers next? Players with 8+
     matches in both periods.
  T5 bootstrap top-10 stability: resample each player's matches 300 times; how often each of the
     actual top 10 stays in the top 10, and how wide their rank range is.
T1-T3 use Spearman-Brown to estimate full-length reliability; T4 is a plain rank correlation.

Writes outputs/phase5/04_reliability_tests.md.
Run: .venv/bin/python analysis/p5_04_reliability_tests.py
"""
import numpy as np
import pandas as pd

import p5_02_ranking_options as p2
import p5_03_wpa_rules as p3
from common import OUT, load, out_dir

N_RANDOM, N_BOOT, SEED, CUT, MIN_M = 200, 300, 7, "2025-01-01", 8
SCORES = ["final", "F", "D", "A", "E"]
L: list[str] = []


def say(s=""):
    print(s)
    L.append(str(s))


def scores(h, side):
    o = p2.methods(h)
    comp = {"F": 100 * h.groupby("pid").adj.sum() / h.groupby("pid").match_id.nunique(),
            "D": o["D_consistency_%"], "A": o.A_pressure_level, "E": o.E_total_pressure_impact}
    z = {k: (v - v.mean()) / v.std() for k, v in comp.items()}
    comp["final"] = 0.7 * z["F"] + 0.3 * z["D"] if side == "bat" else comp["F"]
    return pd.DataFrame(comp)[SCORES]


def sb(r):
    return 2 * r / (1 + r)


def corr(a, b):
    return {c: a[c].corr(b[c], method="spearman") for c in SCORES}


def data(side, f):
    avail = pd.read_csv(OUT / "phase5" / "availability.csv")
    ex = set(avail[(avail.list == f) & avail.exclude.notna()].pid)
    ids = pd.read_csv(OUT / "phase5" / f"{f}.csv", index_col=0).index
    ids = ids[~ids.isin(ex)]
    g = p2.per_match(p2.balls(), side).merge(p3.per_match(p3.balls(), side)[["pid", "match_id", "adj"]],
                                             on=["pid", "match_id"], how="left")
    return g[g.pid.isin(ids)].fillna({"adj": 0}).sort_values(["pid", "date"]).reset_index(drop=True), ids


def run(side, f, names):
    g, ids = data(side, f)
    rng = np.random.default_rng(SEED)
    res = {}
    # T1 odd/even
    h = g.groupby("pid").cumcount() % 2
    res["T1 odd/even split-half"] = {c: sb(v) for c, v in corr(scores(g[h == 0], side), scores(g[h == 1], side)).items()}
    # T2 random splits
    rs = []
    for _ in range(N_RANDOM):
        r = pd.Series(rng.random(len(g)), index=g.index)
        h = (r.groupby(g.pid).rank() > g.groupby("pid").pid.transform("size") / 2).astype(int)
        rs.append({c: sb(v) for c, v in corr(scores(g[h == 0], side), scores(g[h == 1], side)).items()})
    rs = pd.DataFrame(rs)
    res["T2 random split-half (mean of 200)"] = rs.mean().to_dict()
    t2_range = {c: f"{rs[c].quantile(.05):.2f} to {rs[c].quantile(.95):.2f}" for c in SCORES}
    # T3 early vs late
    n = g.groupby("pid").pid.transform("size")
    early = g.groupby("pid").cumcount() < n / 2
    res["T3 early vs late matches"] = {c: sb(v) for c, v in corr(scores(g[early], side), scores(g[~early], side)).items()}
    # T4 predict 2025-26
    past, fut = g[g.date < CUT], g[g.date >= CUT]
    ok = past.groupby("pid").size().ge(MIN_M) & fut.groupby("pid").size().reindex(past.pid.unique()).fillna(0).ge(MIN_M)
    ok = ok[ok].index
    sp, sf = scores(past[past.pid.isin(ok)], side), scores(fut[fut.pid.isin(ok)], side)
    res[f"T4 pre-2025 score -> own 2025-26 score ({len(ok)} players)"] = corr(sp, sf)
    res[f"T4 pre-2025 score -> 2025-26 F ({len(ok)} players)"] = {c: sp[c].corr(sf.F, method="spearman") for c in SCORES}
    # T5 bootstrap top-10 stability
    full = scores(g, side).loc[ids]
    stay, width = {}, {}
    for c in SCORES:
        stay[c], width[c] = [], []
    top = {c: full[c].nlargest(10).index for c in SCORES}
    ranks = {c: [] for c in SCORES}
    for b in range(N_BOOT):
        bs = g.groupby("pid", group_keys=False).sample(frac=1, replace=True, random_state=SEED + b).copy()
        bs["match_id"] = np.arange(len(bs))
        sc = scores(bs, side)
        for c in SCORES:
            rk = sc[c].rank(ascending=False)
            ranks[c].append(rk.reindex(top[c]).to_numpy())
    t5a, t5b = {}, {}
    for c in SCORES:
        r = np.array(ranks[c])
        t5a[c] = (r <= 10).mean()
        t5b[c] = np.median(np.quantile(r, .95, axis=0) - np.quantile(r, .05, axis=0))
    res["T5 top-10 players staying top 10 (share of resamples)"] = t5a
    out = pd.DataFrame(res).T.round(2)
    say(f"## {f.split('_')[1].capitalize()} ({len(ids)} players)\n```\n" + out.to_string() + "\n```")
    say("T2 range of 200 random splits (5-95%): " + ", ".join(f"{c} {v}" for c, v in t2_range.items()))
    say("T5 median width of a top-10 player's 90% rank range: " + ", ".join(f"{c} {v:.0f} places" for c, v in t5b.items()))
    say("T5 per player, final score (share of resamples in top 10):\n```\n" + pd.Series(
        (np.array(ranks["final"]) <= 10).mean(0), index=[names[i] for i in top["final"]]).round(2).to_string() + "\n```\n")


def main():
    names = load("mapping").drop_duplicates("player_id").set_index("player_id").player_name
    say("# Testing the reliability tests\n")
    for side, f in [("bat", "main_batters"), ("bowl", "main_bowlers")]:
        run(side, f, names)
    (out_dir("phase5") / "04_reliability_tests.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
