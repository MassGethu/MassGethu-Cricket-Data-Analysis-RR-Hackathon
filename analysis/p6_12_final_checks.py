"""Phase 6k: final checks asked by the analyst's cricketer contact (2026-11-18).

1. Strike rate (batters) and economy (bowlers), overall and on pressure balls (pressure weight >= 1.5), for the
   combined top 25 (p6_11) plus named players. Regular innings, no-results out (same balls as F).
   Pool percentile = where the value sits among the main eligible pool (100 = best).
   Batters use the last 4 years (same window as their score); bowlers use all years (same as their score).
2. Is Ashutosh Sharma really that good? His matches, how much of his F comes from his best few games, and his rank
   when each top-15 batter loses his own best 1 / 2 / 3 matches (same test for everyone, pool re-scored).
3. Taskin Ahmed vs Krunal Pandya and the other bowlers ranked 11-25: score, rank range, strike-rate/economy checks,
   and the same 'drop best matches' test.

Writes outputs/final/17_final_checks.md and final_checks_{batters,bowlers}.csv.
Run: .venv/bin/python analysis/p6_12_final_checks.py
"""
import numpy as np
import pandas as pd

import p6_10_old_vs_new as p610
import p6_11_final_top10 as p611
from common import OUT, load, out_dir

PRESS, CUT4, MIN_PRESS_BALLS = 1.5, p610.CUT4, 60   # 60 = MIN_HP used for the clarity markers (p5_06)
EXTRA = {"batters": [], "bowlers": ["Krunal Pandya"]}
L: list[str] = []


def say(s=""):
    print(s)
    L.append(str(s))


def ball_table():
    keys = ["match_id", "innings", "innings_ball_num"]
    s = pd.read_csv(OUT / "phase2" / "match_state.csv", low_memory=False,
                    usecols=keys + ["match_date", "ctype", "no_result", "striker_id", "bowler_id", "use_bat", "use_bowl",
                                    "faced", "legal", "runs", "conceded", "dot", "is_four", "is_six", "bowler_wkt",
                                    "dismissed_player_id", "overid"])
    pw = pd.read_csv(OUT / "phase3" / "pressure_weights.csv", usecols=keys + ["pw_bat", "pw_bowl", "usable"])
    s = s.merge(pw, on=keys)
    return s[s.usable.fillna(False) & s.innings.le(2) & ~s.no_result.fillna(False)]


def bat_stats(s, ids):
    s = s[s.use_bat & s.striker_id.isin(ids)]
    out = {}
    for lab, d in [("all", s), ("4y", s[s.match_date >= CUT4])]:
        p = d[d.pw_bat >= PRESS]
        for k, x in [("", d), ("press_", p)]:
            f = x[x.faced]
            g = f.groupby("striker_id")
            outs = x[x.dismissed_player_id == x.striker_id].groupby("striker_id").size()
            out[f"{k}SR_{lab}"] = 100 * g.runs.sum() / g.size()
            out[f"{k}balls_{lab}"] = g.size()
            out[f"{k}balls_per_out_{lab}"] = g.size() / outs.reindex(g.size().index).replace(0, np.nan)
            out[f"{k}boundary_%_{lab}"] = 100 * g.apply(lambda v: (v.is_four | v.is_six).mean())
    return pd.DataFrame(out)


def bowl_stats(s, ids):
    s = s[s.use_bowl & s.bowler_id.isin(ids)]
    out = {}
    for k, x in [("", s), ("press_", s[s.pw_bowl >= PRESS])]:
        g = x.groupby("bowler_id")
        legal = g.legal.sum()
        out[f"{k}economy"] = 6 * g.conceded.sum() / legal
        out[f"{k}balls"] = legal
        out[f"{k}dot_%"] = 100 * x[x.legal].groupby("bowler_id").dot.mean()
        out[f"{k}balls_per_wkt"] = legal / g.bowler_wkt.sum().replace(0, np.nan)
    return pd.DataFrame(out)


def pct(col, pool, better_low):
    """Percentile of each value within the main eligible pool (100 = best)."""
    ref = pool.dropna()
    return col.apply(lambda v: np.nan if pd.isna(v) else
                     round(100 * ((ref > v).mean() if better_low else (ref < v).mean())))


def drop_best(g, side, ids, k):
    """Rank of each id when that player alone loses his own best k matches (by adj); pool re-scored each time."""
    out = {}
    for i in ids:
        mine = g[g.pid == i]
        if side == "bat":
            mine = mine[mine.date >= CUT4]
        worst = mine.nlargest(k, "adj").index
        out[i] = p611.score(g.drop(worst), side).rank(ascending=False, method="first").get(i, np.nan)
    return pd.Series(out)


def main():
    av = pd.read_csv(OUT / "phase5" / "availability.csv")
    s = ball_table()
    names = load("mapping").drop_duplicates("player_id").set_index("player_id").player_name
    for side, role in [("bat", "batters"), ("bowl", "bowlers")]:
        top = pd.read_csv(OUT / "final" / f"final_top10_{role}.csv", index_col="pid")
        pick = pd.read_csv(OUT / "final" / f"{role}_pick_table.csv", index_col="pid")
        extra = pick[pick.name.isin(EXTRA[role])]
        m = pd.read_csv(OUT / "phase5" / f"main_{role}.csv", index_col=0)
        ex = set(av[(av.list == f"main_{role}") & av.exclude.notna()].pid)
        main_ids = m.index[~m.index.isin(ex)]
        stats = (bat_stats if side == "bat" else bowl_stats)(s, main_ids.union(top.index))
        pb = "press_balls_4y" if side == "bat" else "press_balls"
        few = stats[pb].fillna(0) < MIN_PRESS_BALLS   # too few pressure balls: pressure stats not shown
        stats.loc[few, [c for c in stats.columns if c.startswith("press_") and c != pb]] = np.nan
        pool = stats.reindex(main_ids)
        ids = list(top.index) + [i for i in extra.index if i not in top.index]
        t = pd.DataFrame({"name": names.reindex(ids)}, index=ids)
        t["final_rank"] = top["rank"].reindex(ids).astype("Int64")
        t["final_rank"] = t.final_rank.fillna(extra.final_rank.reindex(ids).astype("Int64"))
        t["rank_range_90"] = top.rank_range_90.reindex(ids).fillna(extra.rank_range_90.reindex(ids))
        t["top10_in_resamples_%"] = top["top10_in_resamples_%"].reindex(ids).fillna(extra["top10_in_resamples_%"].reindex(ids))
        st = stats.reindex(ids)
        if side == "bat":
            cols = [("SR_4y", False), ("press_SR_4y", False), ("press_balls_per_out_4y", False),
                    ("SR_all", False), ("press_SR_all", False), ("press_boundary_%_4y", False)]
            t["press_balls_4y"] = st.press_balls_4y
        else:
            cols = [("economy", True), ("press_economy", True), ("press_dot_%", False), ("press_balls_per_wkt", True),
                    ("dot_%", False), ("balls_per_wkt", True)]
            t["press_balls"] = st.press_balls
        for c, low in cols:
            t[c] = st[c].round(1)
            t[f"{c}_pctile"] = pct(st[c], pool[c], low)
        # drop-best-matches test for the top 15 plus extras
        g = p610.data(side, main_ids.union(top.index))
        g = g[g.pid.isin(top.index.union(main_ids))].reset_index(drop=True)
        check = [i for i in ids if (t.final_rank.get(i) or 99) <= 15 or i in extra.index]
        for k in (1, 2, 3):
            t[f"rank_without_best_{k}"] = drop_best(g, side, check, k).reindex(ids).astype("Int64")
        t.to_csv(out_dir("final") / f"final_checks_{role}.csv", index_label="pid")
        show = ["final_rank", "name", "rank_range_90", pb] +[c for c, _ in cols[:4]] + [f"{c}_pctile" for c, _ in cols[:4]] \
               + ["rank_without_best_1", "rank_without_best_2", "rank_without_best_3"]
        say(f"## {role.capitalize()}: strike rate / economy checks and 'drop best matches' test\n"
            f"Pressure = pressure weight >= {PRESS}; pressure stats blank under {MIN_PRESS_BALLS} pressure balls. pctile = percentile in the main pool (100 = best).\n```\n"
            + t.sort_values("final_rank")[show].head(26).to_string(index=False) + "\n```\n")
        if side == "bat":
            aid = names[names == "Ashutosh Sharma"].index[0]
            a = g[g.pid == aid].sort_values("adj", ascending=False)
            a["F"] = 100 * a.adj
            tot = a.F.sum()
            say(f"### Ashutosh Sharma: {len(a)} matches, F per match {a.F.mean():.2f}\n"
                f"Best match {a.F.iloc[0]:.1f} ({100 * a.F.iloc[0] / tot:.0f}% of his total), best 3 = {100 * a.F.head(3).sum() / tot:.0f}% of total, "
                f"matches with F > 0: {(a.F > 0).sum()} of {len(a)}.\n"
                f"Per-match F, best to worst: {', '.join(f'{v:.1f}' for v in a.F)}\n")
            share = {}
            for i in t.index[t.final_rank.fillna(99) <= 10]:
                x = 100 * g[(g.pid == i) & (g.date >= CUT4)].adj.sort_values(ascending=False)
                share[names.get(i, i)] = {"matches_4y": len(x), "best3_share_%": round(100 * x.head(3).sum() / x.sum()),
                                          "F_without_best3": round(x.iloc[3:].mean(), 2), "matches_F>0_%": round(100 * (x > 0).mean())}
            say("Top 10 batters: how much depends on the best 3 matches (last 4 years)\n```\n"
                + pd.DataFrame(share).T.to_string() + "\n```\n")
            ms = pd.read_csv(OUT / "phase2" / "match_state.csv", low_memory=False,
                             usecols=["match_id", "innings", "striker_id", "batting_team_id", "overid", "match_date",
                                      "comp_name", "rrr", "need", "balls_left", "wkts_before"])
            ab = ms[ms.striker_id == aid]
            arr = ab.groupby("match_id").agg(date=("match_date", "first"), comp=("comp_name", "first"), inn=("innings", "first"),
                                             over_in=("overid", "min"), wkts_down=("wkts_before", "min"), rrr_in=("rrr", "first"))
            arr = arr.join(a.set_index("match_id").F.round(1)).sort_values("date")
            say("Ashutosh's innings (over he came in, wickets down, required rate on arrival, F):\n```\n" + arr.to_string() + "\n```\n")
    (out_dir("final") / "17_final_checks.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
