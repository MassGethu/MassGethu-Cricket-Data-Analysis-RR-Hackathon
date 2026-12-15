"""Phase 6b: bowler score with bounce-back (P14b reinstated 2026-11-18 by the analyst).

bowler score = (1 - w) * z(F with rules) + w * z(bounce-back), w = 0.20 (P14b), 0.10 shown as a check.
  F           = rule-adjusted win % added per match (regular innings, no-results out; same as the review shortlist)
  bounce-back = runs-above-expected per 100 balls on the rest of an over after conceding a boundary,
                minus the bowler's own normal (T14). z-scores are clipped at +-3 so a bowler with very few
                'after a boundary' balls cannot dominate.
Tests: repeatability (200 random match splits, Spearman-Brown, like T21 T2) for F alone, 10% and 20%;
top-10 / top-40 overlap with F alone; who moves.

Writes outputs/final/bowlers_bounce_score.csv and 08_bounce.md.
Run: .venv/bin/python analysis/p6_02_bounce.py
"""
import numpy as np
import pandas as pd

import p5_03_wpa_rules as p3
from common import OUT, out_dir

WEIGHTS, N_SPLIT, SEED = [0.0, 0.10, 0.20], 200, 5
KEYS = ["match_id", "innings", "innings_ball_num"]
L: list[str] = []


def say(s=""):
    print(s)
    L.append(str(s))


def player_matches(ids):
    s = p3.balls()
    s = s[s.innings.le(2) & ~s.no_result.fillna(False)]
    f = p3.per_match(s, "bowl")[["pid", "match_id", "adj"]]
    v = pd.read_csv(OUT / "phase4" / "ball_values.csv", usecols=KEYS + ["bowler_id", "val_bowl", "after_boundary_in_over"])
    st = pd.read_csv(OUT / "phase2" / "match_state.csv", low_memory=False, usecols=KEYS + ["use_bowl", "no_result"])
    pw = pd.read_csv(OUT / "phase3" / "pressure_weights.csv", usecols=KEYS + ["usable"])
    v = v.merge(st, on=KEYS).merge(pw, on=KEYS)
    v = v[v.use_bowl & v.usable.fillna(False) & ~v.no_result & v.innings.le(2)].assign(pid=lambda x: x.bowler_id)
    v["ab"] = v.after_boundary_in_over.fillna(False).astype(bool)
    v["vb"] = v.val_bowl.where(v.ab, 0.0)
    b = v.groupby(["pid", "match_id"]).agg(n=("val_bowl", "size"), sv=("val_bowl", "sum"), nb=("ab", "sum"), svb=("vb", "sum")).reset_index()
    g = f.merge(b, on=["pid", "match_id"], how="left").fillna({"n": 0, "sv": 0, "nb": 0, "svb": 0})
    return g[g.pid.isin(ids)]


def scores(h):
    t = h.groupby("pid").agg(adj=("adj", "mean"), n=("n", "sum"), sv=("sv", "sum"), nb=("nb", "sum"), svb=("svb", "sum"))
    F = 100 * t.adj
    bounce = 100 * t.svb / t.nb.where(t.nb > 0) - 100 * t.sv / t.n.where(t.n > 0)
    z = lambda x: ((x - x.mean()) / x.std()).clip(-3, 3).fillna(0)
    out = pd.DataFrame({"F": F, "bounce": bounce})
    for w in WEIGHTS:
        out[f"score_{int(w * 100)}"] = (1 - w) * z(F) + w * z(bounce)
    return out


def main():
    avail = pd.read_csv(OUT / "phase5" / "availability.csv")
    ex = set(avail[(avail.list == "main_bowlers") & avail.exclude.notna()].pid)
    main_b = pd.read_csv(OUT / "phase5" / "main_bowlers.csv", index_col=0)
    ids = main_b.index[~main_b.index.isin(ex)]
    g = player_matches(ids)
    full = scores(g)
    cols = [f"score_{int(w * 100)}" for w in WEIGHTS]
    rng = np.random.default_rng(SEED)
    rel = []
    for _ in range(N_SPLIT):
        r = pd.Series(rng.random(len(g)), index=g.index)
        h = r.groupby(g.pid).rank() > g.groupby("pid").pid.transform("size") / 2
        a, b = scores(g[h]), scores(g[~h])
        rel.append({c: (lambda v: 2 * v / (1 + v))(a[c].corr(b[c], method="spearman")) for c in cols + ["bounce"]})
    rel = pd.DataFrame(rel)
    say("# Bowler score with bounce-back\n")
    say(f"{len(ids)} eligible bowlers (all countries, IPL retirees out).\n")
    t = pd.DataFrame({"repeatability (mean of 200 random splits)": rel.mean().round(2),
                      "5-95% range": rel.quantile(.05).round(2).astype(str) + " to " + rel.quantile(.95).round(2).astype(str)})
    for k in (10, 40):
        t[f"top{k} same as F alone"] = [len(set(full[c].nlargest(k).index) & set(full.score_0.nlargest(k).index))
                                        if c != "bounce" else np.nan for c in t.index]
    say("```\n" + t.rename(index={"score_0": "F alone", "score_10": "90% F + 10% bounce", "score_20": "80% F + 20% bounce (P14b)",
                                   "bounce": "bounce-back alone"}).to_string() + "\n```")
    full["name"] = main_b.name.reindex(full.index)
    full["bounce_balls"] = g.groupby("pid").nb.sum()
    for c in cols:
        full["rank_" + c.split("_")[1]] = full[c].rank(ascending=False).astype(int)
    top = full.sort_values("score_20", ascending=False)
    say("\nTop 15 with 20% bounce-back:\n```\n" + top.head(15)[["name", "F", "bounce", "bounce_balls", "rank_0", "rank_10", "rank_20"]].round(1).to_string() + "\n```")
    mv = full[(full.rank_0 <= 40) | (full.rank_20 <= 40)].assign(move=lambda x: x.rank_0 - x.rank_20)
    say("\nBiggest movers within the top 40 (rank F alone -> with 20%):\n```\n" + mv.reindex(mv.move.abs().sort_values(ascending=False).index).head(10)[
        ["name", "bounce", "bounce_balls", "rank_0", "rank_20"]].round(1).to_string() + "\n```")
    full.to_csv(out_dir("final") / "bowlers_bounce_score.csv")
    (out_dir("final") / "08_bounce.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
