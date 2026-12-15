"""Phase 6i: is the new ranking better than the old one? (analyst 2026-11-18)

Old vs new, per role (main eligible pool, P22b):
  batters  old = observed F with rules, all years            new = half-shrunk F, last 4 years (P29)
  bowlers  old = 90% z(observed F) + 10% z(bounce-back)       new = 90% z(full-shrunk F) + 10% z(bounce) (P28)
Shrinkage is always refitted on the data each score sees (no leakage between halves / periods).
Tests
  T1 player random halves (200): Spearman-Brown repeatability.
  T2 whole-fixture random halves (200): stricter, a match never sits in both halves.
  T3 early vs late half of each player's matches.
  T4 predict the future at 3 cut-offs (2024-01-01, 2024-07-01, 2025-01-01): score from matches before the cut-off
     (new batter rule = last 4 years before the cut-off) vs observed F after it; players with 8+ matches on both
     sides. Rank correlation, and how many of the future top 10 / top 30 the past top 10 / top 30 found.
  T5 fixture bootstrap (300): how often the full-data top 10 / top 30 players stay in the resampled top 10 / 30.
Writes outputs/final/15_old_vs_new.md and old_vs_new_detail.csv.
Run: .venv/bin/python analysis/p6_10_old_vs_new.py
"""
import numpy as np
import pandas as pd

import p5_03_wpa_rules as p3
import p6_02_bounce as p62
from common import OUT, out_dir

CUT4, SEED, N, NB = "2022-11-18", 77, 200, 300
CUTOFFS = ["2024-01-01", "2024-07-01", "2025-01-01"]
L: list[str] = []


def say(s=""):
    print(s)
    L.append(str(s))


def z(x):
    return ((x - x.mean()) / x.std()).clip(-3, 3).fillna(0)


def shrink(g, strength):
    t = (100 * g.adj).groupby(g.pid).agg(["mean", "var", "count"])
    noise = (t["var"] / t["count"]).fillna(t["var"].mean())
    tau = max(0.0, t["mean"].var() - noise.mean())
    trust = 1 - strength * (1 - tau / (tau + noise))
    return t["mean"].mean() + trust * (t["mean"] - t["mean"].mean())


def bat_old(g, end=None):
    return 100 * g.groupby("pid").adj.mean()


def bat_new(g, end=None):
    start = CUT4 if end is None else str((pd.Timestamp(end) - pd.DateOffset(years=4)).date())
    return shrink(g[g.date >= start], 0.5)


def bowl(g, strength):
    b = p62.scores(g)
    f = 100 * g.groupby("pid").adj.mean() if strength == 0 else shrink(g, strength)
    return 0.9 * z(f.reindex(b.index)) + 0.1 * z(b.bounce)


SCORERS = {"bat": {"old": bat_old, "new": bat_new},
           "bowl": {"old": lambda g, end=None: bowl(g, 0), "new": lambda g, end=None: bowl(g, 1)}}


def sb(a, b):
    j = a.index.intersection(b.index)
    r = a[j].corr(b[j], method="spearman")
    return 2 * r / (1 + r)


def data(side, ids):
    s = p3.balls()
    s = s[s.innings.le(2) & ~s.no_result.fillna(False)]
    pm = p3.per_match(s, side)[["pid", "match_id", "adj", "date"]]
    if side == "bat":
        g = pm[pm.pid.isin(ids)]
    else:
        g = p62.player_matches(ids).merge(pm[["pid", "match_id", "date"]], on=["pid", "match_id"])
    return g.reset_index(drop=True)


def main():
    av = pd.read_csv(OUT / "phase5" / "availability.csv")
    rng = np.random.default_rng(SEED)
    detail, summary = [], {}
    say("# Old vs new ranking: which is better?\n")
    for side, role in [("bat", "batters"), ("bowl", "bowlers")]:
        m = pd.read_csv(OUT / "phase5" / f"main_{role}.csv", index_col=0)
        ex = set(av[(av.list == f"main_{role}") & av.exclude.notna()].pid)
        g = data(side, m.index[~m.index.isin(ex)])
        sc = SCORERS[side]
        res = {k: {} for k in sc}
        # T1 / T2
        for test in ["T1 player halves", "T2 fixture halves"]:
            vals = {k: [] for k in sc}
            mids = g.match_id.unique()
            for _ in range(N):
                if test.startswith("T1"):
                    r = pd.Series(rng.random(len(g)), index=g.index)
                    h = (r.groupby(g.pid).rank() > g.groupby("pid").pid.transform("size") / 2).to_numpy()
                else:
                    h = g.match_id.isin(rng.permutation(mids)[:len(mids) // 2]).to_numpy()
                for k, f in sc.items():
                    vals[k].append(sb(f(g[h]), f(g[~h])))
            for k in sc:
                res[k][test] = np.nanmean(vals[k])
                detail += [(role, test, k, v) for v in vals[k]]
        # T3
        gg = g.sort_values(["pid", "date"])
        early = (gg.groupby("pid").cumcount() < gg.groupby("pid").pid.transform("size") / 2).reindex(g.index).to_numpy()
        for k, f in sc.items():
            res[k]["T3 early vs late"] = sb(f(g[early]), f(g[~early]))
        # T4
        for cut in CUTOFFS:
            past, fut = g[g.date < cut], g[g.date >= cut]
            ok = past.groupby("pid").size().ge(8) & fut.groupby("pid").size().reindex(past.pid.unique()).fillna(0).ge(8)
            ok = ok[ok].index
            target = 100 * fut[fut.pid.isin(ok)].groupby("pid").adj.mean()
            for k, f in sc.items():
                p = f(past[past.pid.isin(ok)], end=cut).reindex(ok).dropna()
                res[k][f"T4 {cut} corr"] = p.corr(target.reindex(p.index), method="spearman")
                res[k][f"T4 {cut} top10 found"] = len(set(p.nlargest(10).index) & set(target.nlargest(10).index))
                res[k][f"T4 {cut} top30 found"] = len(set(p.nlargest(30).index) & set(target.nlargest(30).index))
            res["old"][f"T4 {cut} players"] = res["new"][f"T4 {cut} players"] = len(ok)
        # T5
        full = {k: f(g) for k, f in sc.items()}
        mids = g.match_id.unique()
        by_m = {mid: idx for mid, idx in g.groupby("match_id").indices.items()}
        stay = {k: {10: [], 30: []} for k in sc}
        for _ in range(NB):
            pick = rng.choice(mids, len(mids))
            rows = np.concatenate([by_m[x] for x in pick])
            b = g.iloc[rows].copy()
            b["match_id"] = np.arange(len(b))   # each resampled copy counts as its own match
            for k, f in sc.items():
                s_ = f(b)
                for n in (10, 30):
                    stay[k][n].append(len(set(full[k].nlargest(n).index) & set(s_.nlargest(n).index)) / n)
        for k in sc:
            for n in (10, 30):
                res[k][f"T5 top{n} kept in resamples %"] = 100 * np.mean(stay[k][n])
        t = pd.DataFrame(res)
        t["better"] = np.where(t.index.str.contains("players"), "", np.where(t.new > t.old + 1e-9, "new", np.where(t.new < t.old - 1e-9, "old", "same")))
        summary[role] = t
        say(f"## {role.capitalize()}\nold = {'observed F, all years' if side == 'bat' else 'observed F + 10% bounce'}; "
            f"new = {'half-shrunk F, last 4 years' if side == 'bat' else 'full-shrunk F + 10% bounce'}\n```\n" + t.round(3).to_string() + "\n```")
        tl = t[t.better != ""]
        say(f"New better on {int((tl.better == 'new').sum())} of {len(tl)} measures, old better on {int((tl.better == 'old').sum())}, "
            f"same on {int((tl.better == 'same').sum())}.\n")
    pd.DataFrame(detail, columns=["role", "test", "version", "value"]).to_csv(out_dir("final") / "old_vs_new_detail.csv", index=False)
    (out_dir("final") / "15_old_vs_new.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
