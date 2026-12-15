"""Phase 6f: bowler ranking score on shrunk F (P28, analyst 2026-11-18): shrunk rank for bowlers, observed for batters.

bowler score = 0.9 * z(shrunk F) + 0.1 * z(bounce-back), z clipped at +-3 (bounce part as in p6_02 / P14e).
Shrunk F = empirical-Bayes shrinkage of each bowler's per-match F towards the pool mean, using his own
match-to-match variance (same formula as the review's 'shrink F', r_02):
    trust = tau / (tau + var_i / n_i),  tau = max(0, var(means) - mean(var_i / n_i))
Tests: repeatability over 200 random match splits with shrinkage refitted inside each half, and pre-2025 score
predicting 2025-26 F, for observed 90/10 vs shrunk 90/10.

Writes outputs/final/bowlers_final_score.csv and 13_bowler_shrunk.md.
Run: .venv/bin/python analysis/p6_07_bowler_shrunk.py
"""
import numpy as np
import pandas as pd

import p6_02_bounce as p62
from common import OUT, out_dir

N_SPLIT, SEED = 200, 21
L: list[str] = []


def say(s=""):
    print(s)
    L.append(str(s))


def z(x):
    return ((x - x.mean()) / x.std()).clip(-3, 3).fillna(0)


def shrink(g):
    t = (100 * g.adj).groupby(g.pid).agg(["mean", "var", "count"])
    noise = t["var"] / t["count"]
    tau = max(0.0, t["mean"].var() - noise.mean())
    trust = tau / (tau + noise)
    return t["mean"].mean() + trust * (t["mean"] - t["mean"].mean()), trust


def scores(g):
    b = p62.scores(g)
    sf, trust = shrink(g)
    out = pd.DataFrame({"F": b.F, "shrunk_F": sf, "trust": trust, "bounce": b.bounce})
    out["observed_90_10"] = 0.9 * z(out.F) + 0.1 * z(out.bounce)
    out["shrunk_90_10"] = 0.9 * z(out.shrunk_F) + 0.1 * z(out.bounce)
    return out


def main():
    av = pd.read_csv(OUT / "phase5" / "availability.csv")
    ex = set(av[(av.list == "main_bowlers") & av.exclude.notna()].pid)
    m = pd.read_csv(OUT / "phase5" / "main_bowlers.csv", index_col=0)
    ids = m.index[~m.index.isin(ex)]
    g = p62.player_matches(ids)
    full = scores(g)
    rng = np.random.default_rng(SEED)
    cols = ["observed_90_10", "shrunk_90_10"]
    rel = []
    for _ in range(N_SPLIT):
        r = pd.Series(rng.random(len(g)), index=g.index)
        h = r.groupby(g.pid).rank() > g.groupby("pid").pid.transform("size") / 2
        a, b = scores(g[h]), scores(g[~h])
        rel.append({c: (lambda v: 2 * v / (1 + v))(a[c].corr(b[c], method="spearman")) for c in cols})
    rel = pd.DataFrame(rel)
    dates = g.merge(p62.p3.per_match(p62.p3.balls(), "bowl")[["pid", "match_id", "date"]], on=["pid", "match_id"])
    past, fut = g[dates.date.lt("2025-01-01").to_numpy()], g[dates.date.ge("2025-01-01").to_numpy()]
    ok = past.groupby("pid").size().ge(8) & fut.groupby("pid").size().reindex(past.pid.unique()).fillna(0).ge(8)
    ok = ok[ok].index
    sp, sf = scores(past[past.pid.isin(ok)]), scores(fut[fut.pid.isin(ok)])
    say("# Bowler score on shrunk F\n")
    say(f"{len(ids)} eligible bowlers. Repeatability = mean of {N_SPLIT} random match splits (shrinkage refitted in each half); "
        f"future = pre-2025 score vs 2025-26 observed F ({len(ok)} bowlers with 8+ matches in each period).\n")
    t = pd.DataFrame({"repeatability": rel.mean().round(3), "5-95%": rel.quantile(.05).round(2).astype(str) + " to " + rel.quantile(.95).round(2).astype(str),
                      "future corr": [round(sp[c].corr(sf.F, method="spearman"), 3) for c in cols],
                      "future top30 found": [len(set(sp[c].nlargest(30).index) & set(sf.F.nlargest(30).index)) for c in cols]}, index=cols)
    say("```\n" + t.to_string() + "\n```")
    full["name"] = m.name.reindex(full.index)
    full["rank_observed_90_10"] = full.observed_90_10.rank(ascending=False).astype(int)
    full["final_rank"] = full.shrunk_90_10.rank(ascending=False).astype(int)
    full = full.sort_values("final_rank")
    full.to_csv(out_dir("final") / "bowlers_final_score.csv")
    say("\nNew bowler top 15 (final_rank = shrunk F 90% + bounce-back 10%):\n```\n" + full.head(15)[
        ["final_rank", "rank_observed_90_10", "name", "F", "shrunk_F", "trust", "bounce"]].round(2).to_string() + "\n```")
    (out_dir("final") / "13_bowler_shrunk.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
