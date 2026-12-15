"""Phase 6d: recency check. Does it matter that a 2022 match counts the same as a 2026 match?

Main lists (P22b pool), F with rules per match (regular innings, no-results out). Versions:
  all years (current), 2024-26 only, 2025-26 only, and time-weighted (each match weighted by
  0.5 ** (years before the latest match date / HALF_LIFE), half-life 2 years).
Players need 8+ matches in a version to be ranked in it. Reports top-10 / top-40 overlap with the current
ranking and the biggest movers. F only (bowlers' 10% bounce-back is left out here; it moves no top-40 names).

Writes outputs/final/recency_{batters,bowlers}.csv and 10_recency.md.
Run: .venv/bin/python analysis/p6_04_recency.py
"""
import pandas as pd

import p5_03_wpa_rules as p3
from common import OUT, out_dir

HALF_LIFE, MIN_M = 2.0, 8
L: list[str] = []


def say(s=""):
    print(s)
    L.append(str(s))


def main():
    s = p3.balls()
    s = s[s.innings.le(2) & ~s.no_result.fillna(False)]
    av = pd.read_csv(OUT / "phase5" / "availability.csv")
    out = out_dir("final")
    say("# Recency check\n")
    for side, role in [("bat", "batters"), ("bowl", "bowlers")]:
        m = pd.read_csv(OUT / "phase5" / f"main_{role}.csv", index_col=0)
        ex = set(av[(av.list == f"main_{role}") & av.exclude.notna()].pid)
        ids = m.index[~m.index.isin(ex)]
        g = p3.per_match(s, side)
        g = g[g.pid.isin(ids)].copy()
        g["date"] = pd.to_datetime(g.date)
        g["adj"] *= 100
        yrs = (g.date.max() - g.date).dt.days / 365.25
        g["w"] = 0.5 ** (yrs / HALF_LIFE)
        v = {"all years": g.groupby("pid").adj.mean()}
        for lab, start in [("2024-26", "2024-01-01"), ("2025-26", "2025-01-01")]:
            h = g[g.date >= start]
            n = h.groupby("pid").size()
            v[lab] = h.groupby("pid").adj.mean()[n >= MIN_M]
        v["time-weighted (half-life 2y)"] = (g.adj * g.w).groupby(g.pid).sum() / g.w.groupby(g.pid).sum()
        t = pd.DataFrame(v)
        t.insert(0, "name", m.name.reindex(t.index))
        base10, base40 = set(t["all years"].nlargest(10).index), set(t["all years"].nlargest(40).index)
        rows = {}
        for c in list(v)[1:]:
            rows[c] = {"players ranked": t[c].notna().sum(),
                       "top10 same": len(base10 & set(t[c].nlargest(10).index)),
                       "top40 same": len(base40 & set(t[c].nlargest(40).index)),
                       "rank agreement": round(t["all years"].corr(t[c], method="spearman"), 2)}
        ranks = t[list(v)].rank(ascending=False)
        t = t.join(ranks.add_prefix("rank_"))
        t.sort_values("rank_all years").to_csv(out / f"recency_{role}.csv")
        say(f"## {role.capitalize()} ({len(t)})\n```\n" + pd.DataFrame(rows).T.to_string() + "\n```")
        tw = "rank_time-weighted (half-life 2y)"
        say("Current top 10 under each version (rank):\n```\n" + t.sort_values("rank_all years").head(10)[
            ["name", "rank_all years", "rank_2024-26", "rank_2025-26", tw]].to_string(index=False) + "\n```")
        mv = t[(t["rank_all years"] <= 40) | (t[tw] <= 40)].assign(move=lambda x: x["rank_all years"] - x[tw])
        say("Biggest movers with time-weighting (top 40 either way):\n```\n" + mv.reindex(mv.move.abs().sort_values(ascending=False).index).head(8)[
            ["name", "rank_all years", tw, "rank_2025-26"]].to_string(index=False) + "\n```\n")
    (out / "10_recency.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
