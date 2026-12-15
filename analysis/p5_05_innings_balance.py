"""Phase 5e: does F (rule-adjusted WPA per match) punish players who mostly bat/bowl in the first innings,
and do our reliability splits get confused by match conditions?

1. Per-match F in the first innings vs the chase (batters: innings they batted; bowlers: innings they bowled;
   super-over innings count with the main innings the player played in that match).
2. Each player's share of chase matches, and how it relates to his F.
3. Innings-balanced F: each player-match value is standardised within its innings type
   (minus that innings type's mean, divided by its spread), so a first-innings performance is judged
   against other first-innings performances. Then averaged per player, scaled back to F's units.
4. Reliability with random splits (200) and with MATCHED random splits (each half gets the same share of
   first-innings and chase matches for every player), for F and innings-balanced F.
5. Who moves in the top 30.
Main list after P22 exclusions.

Writes outputs/phase5/05_innings_balance.md.
Run: .venv/bin/python analysis/p5_05_innings_balance.py
"""
import numpy as np
import pandas as pd

import p5_03_wpa_rules as p3
from common import OUT, load, out_dir

N, SEED = 200, 11
L: list[str] = []


def say(s=""):
    print(s)
    L.append(str(s))


def player_matches(s, side, ids):
    if side == "bat":
        d = s[s.faced & s.use_bat & s.real].assign(pid=s.striker_id, adj=s.wpa * s.boost_bat)
    else:
        d = s[s.use_bowl & s.real].assign(pid=s.bowler_id, adj=-s.wpa * s.boost_bowl)
    d = d[d.pid.isin(ids)]
    main = d[d.innings.isin([1, 2])].groupby(["pid", "match_id"]).innings.min().rename("inn")
    g = d.groupby(["pid", "match_id"]).agg(adj=("adj", "sum"), date=("match_date", "first")).join(main).reset_index()
    return g.dropna(subset=["inn"])


def add_balanced(g):
    stats = g.groupby("inn").adj.agg(["mean", "std"])
    pooled_sd = g.adj.std()
    g["bal"] = (g.adj - g.inn.map(stats["mean"])) / g.inn.map(stats["std"]) * pooled_sd
    return g, stats


def per_player(g):
    m = g.groupby("pid")
    return pd.DataFrame({"F": 100 * m.adj.mean(), "F_balanced": 100 * m.bal.mean(),
                         "chase_share": 100 * m.inn.apply(lambda x: (x == 2).mean()), "matches": m.size()})


def split_rel(g, rng, matched):
    out = []
    for _ in range(N):
        r = pd.Series(rng.random(len(g)), index=g.index)
        keys = [g.pid, g.inn] if matched else [g.pid]
        rk = r.groupby(keys).rank()
        size = g.groupby(["pid", "inn"] if matched else ["pid"]).pid.transform("size")
        h = rk > size / 2
        a, b = per_player(g[h]), per_player(g[~h])
        out.append({c: (lambda v: 2 * v / (1 + v))(a[c].corr(b[c], method="spearman")) for c in ["F", "F_balanced"]})
    return pd.DataFrame(out).mean()


def main():
    s = p3.balls()
    avail = pd.read_csv(OUT / "phase5" / "availability.csv")
    names = load("mapping").drop_duplicates("player_id").set_index("player_id").player_name
    rng = np.random.default_rng(SEED)
    say("# First innings vs chase in F\n")
    for side, f in [("bat", "main_batters"), ("bowl", "main_bowlers")]:
        ex = set(avail[(avail.list == f) & avail.exclude.notna()].pid)
        ids = pd.read_csv(OUT / "phase5" / f"{f}.csv", index_col=0).index
        ids = ids[~ids.isin(ex)]
        g, stats = add_balanced(player_matches(s, side, ids))
        p = per_player(g)
        say(f"## {f.split('_')[1].capitalize()} ({len(p)} players)\n")
        st = stats.assign(mean=lambda x: 100 * x["mean"], std=lambda x: 100 * x["std"]).rename(
            index={1: "1st innings", 2: "chase"}, columns={"mean": "avg F per match", "std": "spread per match"})
        say("Per player-match (win % added):\n```\n" + st.round(2).to_string() + "\n```")
        say(f"Players' chase share: median {p.chase_share.median():.0f}%, middle 80% "
            f"{p.chase_share.quantile(.1):.0f}%-{p.chase_share.quantile(.9):.0f}%. "
            f"Rank correlation chase share vs F: {p.chase_share.corr(p.F, method='spearman'):.2f}; "
            f"vs innings-balanced F: {p.chase_share.corr(p.F_balanced, method='spearman'):.2f}.")
        say(f"F vs innings-balanced F rank agreement: {p.F.corr(p.F_balanced, method='spearman'):.2f}; "
            + ", ".join(f"top{k} overlap {len(set(p.F.nlargest(k).index) & set(p.F_balanced.nlargest(k).index))}/{k}"
                        for k in (10, 20, 30)))
        rel = pd.DataFrame({"random splits": split_rel(g, rng, False), "matched splits (same innings mix)": split_rel(g, rng, True)})
        say("Reliability (full-length, mean of 200 splits):\n```\n" + rel.T.round(2).to_string() + "\n```")
        p["name"] = p.index.map(names)
        p["rank_F"] = p.F.rank(ascending=False).astype(int)
        p["rank_bal"] = p.F_balanced.rank(ascending=False).astype(int)
        top = p[(p.rank_F <= 30) | (p.rank_bal <= 30)]
        mv = top[(top.rank_F <= 30) != (top.rank_bal <= 30)].sort_values("rank_bal")
        say("Top-30 changes (in = balanced top 30 only, out = F top 30 only):\n```\n"
            + mv[["name", "chase_share", "matches", "F", "F_balanced", "rank_F", "rank_bal"]].round(1).to_string() + "\n```")
        say("Balanced top 10:\n```\n" + p.sort_values("F_balanced", ascending=False).head(10)[
            ["name", "chase_share", "F", "F_balanced", "rank_F"]].round(1).to_string() + "\n```\n")
    (out_dir("phase5") / "05_innings_balance.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
