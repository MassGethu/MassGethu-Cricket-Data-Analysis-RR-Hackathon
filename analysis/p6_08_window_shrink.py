"""Phase 6g: analyst idea (2026-11-18): use only the past 4 years (matches since 18 Nov 2022) and lighter shrinkage.

Versions, per role (main eligible pool, P22b; 8+ matches in the window to stay ranked):
  window: all years vs last 4 years
  shrinkage strength s: 0 (observed), 0.5 (half), 1 (full); trust_s = 1 - s * (1 - trust)
Score: batters F (shrunk as stated); bowlers 0.9 z(F_s) + 0.1 z(bounce-back) (P14e).
Reports: share of matches dropped by the window, repeatability (200 random splits, shrinkage refitted in each
half), pre-2025 -> 2025-26 F prediction (only defined for the all-years window), and top-10 / top-30 overlap
with the current final ranking, plus each version's top 10.

Writes outputs/final/14_window_shrink.md and window_shrink_{batters,bowlers}.csv.
Run: .venv/bin/python analysis/p6_08_window_shrink.py
"""
import numpy as np
import pandas as pd

import p5_03_wpa_rules as p3
import p6_02_bounce as p62
from common import OUT, out_dir

CUT, N_SPLIT, SEED, MIN_M = "2022-11-18", 200, 33, 8
L: list[str] = []


def say(s=""):
    print(s)
    L.append(str(s))


def z(x):
    return ((x - x.mean()) / x.std()).clip(-3, 3).fillna(0)


def shrink(g, strength):
    t = (100 * g.adj).groupby(g.pid).agg(["mean", "var", "count"])
    noise = t["var"] / t["count"]
    tau = max(0.0, t["mean"].var() - noise.mean())
    trust = 1 - strength * (1 - tau / (tau + noise))
    return t["mean"].mean() + trust * (t["mean"] - t["mean"].mean())


def score(g, side, strength):
    keep = g.groupby("pid").size().ge(MIN_M)
    g = g[g.pid.isin(keep[keep].index)]
    f = shrink(g, strength)
    if side == "bat":
        return f
    b = p62.scores(g)
    return 0.9 * z(f.reindex(b.index)) + 0.1 * z(b.bounce)


def data(side, ids):
    s = p3.balls()
    s = s[s.innings.le(2) & ~s.no_result.fillna(False)]
    dates = p3.per_match(s, side)[["pid", "match_id", "date"]]
    if side == "bat":
        g = p3.per_match(s, side)[["pid", "match_id", "adj"]]
        g = g[g.pid.isin(ids)]
    else:
        g = p62.player_matches(ids)
    return g.merge(dates, on=["pid", "match_id"])


def rel(g, side, strength, rng):
    out = []
    for _ in range(N_SPLIT):
        r = pd.Series(rng.random(len(g)), index=g.index)
        h = r.groupby(g.pid).rank() > g.groupby("pid").pid.transform("size") / 2
        a, b = score(g[h], side, strength), score(g[~h], side, strength)
        j = a.index.intersection(b.index)
        v = a[j].corr(b[j], method="spearman")
        out.append(2 * v / (1 + v))
    return np.mean(out)


def main():
    av = pd.read_csv(OUT / "phase5" / "availability.csv")
    rng = np.random.default_rng(SEED)
    say("# Past-4-years window and lighter shrinkage\n")
    for side, role in [("bat", "batters"), ("bowl", "bowlers")]:
        m = pd.read_csv(OUT / "phase5" / f"main_{role}.csv", index_col=0)
        ex = set(av[(av.list == f"main_{role}") & av.exclude.notna()].pid)
        ids = m.index[~m.index.isin(ex)]
        g = data(side, ids)
        cur = pd.read_csv(OUT / "final" / f"{role}_pick_table.csv", index_col="pid").final_rank
        cur10, cur30 = set(cur[cur <= 10].index), set(cur[cur <= 30].index)
        say(f"## {role.capitalize()}\nMatches before {CUT}: {100 * (g.date < CUT).mean():.0f}% of all player-matches.\n")
        rows, tops, ranks = {}, {}, {}
        for win in ["all years", "last 4 years"]:
            gw = g if win == "all years" else g[g.date >= CUT]
            for st, lab in [(0, "observed"), (0.5, "half shrink"), (1, "full shrink")]:
                name = f"{win}, {lab}"
                sc = score(gw, side, st)
                r = sc.rank(ascending=False)
                ranks[name] = r
                row = {"repeatability": round(rel(gw, side, st, rng), 3)}
                if win == "all years":
                    past, fut = g[g.date < "2025-01-01"], g[g.date >= "2025-01-01"]
                    sp = score(past, side, st)
                    ff = (100 * fut.adj).groupby(fut.pid).agg(["mean", "count"])
                    j = sp.index.intersection(ff[ff["count"] >= MIN_M].index)
                    row["predicts 2025-26 F"] = round(sp[j].corr(ff.loc[j, "mean"], method="spearman"), 3)
                top10, top30 = set(sc.nlargest(10).index), set(sc.nlargest(30).index)
                row["top10 same as current"] = len(top10 & cur10)
                row["top30 same as current"] = len(top30 & cur30)
                rows[name] = row
                tops[name] = [m.name.get(i, i) for i in sc.nlargest(10).index]
        say("```\n" + pd.DataFrame(rows).T.to_string() + "\n```")
        say("Top 10 by version:\n```\n" + pd.DataFrame(tops, index=range(1, 11)).T.to_string() + "\n```")
        rk = pd.DataFrame(ranks)
        rk.insert(0, "name", m.name.reindex(rk.index))
        rk.sort_values(rk.columns[1]).to_csv(out_dir("final") / f"window_shrink_{role}.csv")
        for nm in ["Virat Kohli", "Sufiyan Muqeem", "Rashid Khan", "Vaibhav Sooryavanshi"]:
            if nm in set(rk.name):
                say(f"- {nm}: " + ", ".join(f"{c} {int(v) if pd.notna(v) else '-'}" for c, v in rk[rk.name == nm].iloc[0, 1:].items()))
        say("")
    (out_dir("final") / "14_window_shrink.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
