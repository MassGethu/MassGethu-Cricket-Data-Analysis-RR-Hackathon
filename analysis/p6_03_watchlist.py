"""Phase 6c: emerging / limited-chance watch-lists (P5b), scored the same way as the main lists.

Pool: outputs/phase5/watch_{batters,bowlers}.csv (100-249 balls and active 2025/26, labelled Emerging = debut
2024+ or Limited-chance veteran, plus emerging players with 250+ balls marked main+watch), minus IPL retirees (P22b).
Batting watch-list keeps only players whose typical (median) batting position is 1-7 (fixes the old bug where
bowlers who rarely bat filled it).
Score: batters half-shrunk F with rules over the last 4 years (P29); bowlers 90% z(half-shrunk F) + 10% z(bounce-back) (P14e, P28). Regular innings, no-results out.
Half-strength shrinkage (P5b): trust' = 1 - 0.5 * (1 - trust), trust from the watch pool's own spread vs noise.
Rank range: 90% range over 500 resamples of each player's matches.

Writes outputs/final/watch_{batters,bowlers}.csv and 09_watchlist.md.
Run: .venv/bin/python analysis/p6_03_watchlist.py
"""
import numpy as np
import pandas as pd

import p5_03_wpa_rules as p3
import p6_02_bounce as p62
from common import OUT, load, out_dir

N_BOOT, SEED, MAX_POS = 500, 9, 7
L: list[str] = []


def say(s=""):
    print(s)
    L.append(str(s))


def pool(role):
    w = pd.read_csv(OUT / "phase5" / f"watch_{role}.csv", index_col="pid")
    av = pd.read_csv(OUT / "phase5" / "availability.csv")
    ex = set(av[(av.list == f"watch_{role}") & av.exclude.notna()].pid)
    return w[~w.index.isin(ex)]


def bat_matches(ids):
    s = p3.balls()
    s = s[s.innings.le(2) & ~s.no_result.fillna(False)]
    g = p3.per_match(s, "bat")[["pid", "match_id", "adj", "date"]]
    return g[g.pid.isin(ids)]


def score(g, role):
    if role == "batters":   # P29: batters on half-shrunk F over the last 4 years (matches since 18 Nov 2022)
        shr, _ = half_shrink(g[g.date >= "2022-11-18"], None, role)
        return shr
    # P28: bowlers on 90% z(half-shrunk F) + 10% z(bounce-back).
    b = p62.scores(g)
    shr, _ = half_shrink(g, None, role)
    zc = lambda x: ((x - x.mean()) / x.std()).clip(-3, 3).fillna(0)
    return 0.9 * zc(shr.reindex(b.index)) + 0.1 * zc(b.bounce)


def half_shrink(g, x, role):
    """Half-strength empirical-Bayes shrinkage of F (per-match means), applied to the ranking score's F part."""
    t = (100 * g.adj).groupby(g.pid).agg(["mean", "var", "count"])
    noise = t["var"] / t["count"]
    tau = max(t["mean"].var() - noise.mean(), 0)
    trust = 1 - 0.5 * (1 - tau / (tau + noise))
    return t["mean"].mean() + trust * (t["mean"] - t["mean"].mean()), trust


def main():
    pos = load("balls").groupby("striker_id").batting_order.median()
    out = out_dir("final")
    say("# Watch-lists (P5b): emerging and limited-chance players\n")
    for role in ["batters", "bowlers"]:
        w = pool(role)
        if role == "batters":
            w = w[pos.reindex(w.index) <= MAX_POS]
            g = bat_matches(w.index)
        else:
            g = p62.player_matches(w.index)
        sc = score(g, role)
        shr, trust = half_shrink(g, sc, role)
        rng = np.random.default_rng(SEED)
        ranks = []
        for _ in range(N_BOOT):
            b = g.groupby("pid", group_keys=False).sample(frac=1, replace=True, random_state=int(rng.integers(1e9))).copy()
            b["match_id"] = np.arange(len(b))
            ranks.append(score(b, role).rank(ascending=False))
        r = pd.concat(ranks, axis=1)
        t = pd.DataFrame({"name": w.name, "label": w.label, "group": w.group, "matches": g.groupby("pid").size(),
                          "balls": w.balls, "ipl_share_%": w["ipl_share_%"].round(0),
                          "F": (100 * g.groupby("pid").adj.mean()).round(2), "score": sc.round(3),
                          "half_shrunk_F": shr.round(2), "trust": trust.round(2),
                          "rank_range_90": r.quantile(.05, axis=1).round().astype("Int64").astype(str) + "-"
                          + r.quantile(.95, axis=1).round().astype("Int64").astype(str),
                          "league_clutch_moments": w.league_clutch_moments}).dropna(subset=["score"])
        if role == "batters":
            t["typical_position"] = pos.reindex(t.index)
        t.insert(0, "rank", t.score.rank(ascending=False).astype(int))
        t["half_shrunk_rank"] = t.half_shrunk_F.rank(ascending=False).astype(int)
        t = t.sort_values("rank")
        t.to_csv(out / f"watch_{role}.csv")
        say(f"## {role.capitalize()} watch-list ({len(t)} players; "
            + ", ".join(f"{k} {v}" for k, v in t.label.value_counts().items()) + ")\n```\n"
            + t.head(15)[["rank", "name", "label", "group", "matches", "ipl_share_%", "F", "half_shrunk_rank", "rank_range_90"]].to_string(index=False) + "\n```")
    (out / "09_watchlist.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
