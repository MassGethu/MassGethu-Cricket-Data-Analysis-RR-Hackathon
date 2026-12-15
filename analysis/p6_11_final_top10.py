"""Phase 6j: final top 10 batters and bowlers under pressure (P30), with a combined-pool check.

Scores (unchanged, P28 / P29 / P30):
  batters  half-shrunk F with rules, matches since 18 Nov 2022 (8+ matches in that window)
  bowlers  0.9 z(full-shrunk F, all years) + 0.1 z(bounce-back)
Combined-pool check: main eligible pool (P22b) plus watch-list players with 10+ matches (batters: typical position
1-7), all scored on the SAME rules in one pool, so a watch-list player is not left out only because of the list he
sits on. Shrinkage takes care of the smaller samples.
Uncertainty: 300 whole-fixture bootstrap resamples of the combined pool -> 90% rank range and % of resamples in the top 10.

Writes outputs/final/final_top10_{batters,bowlers}.csv (top 25 of the combined pool) and 16_final_top10.md.
Run: .venv/bin/python analysis/p6_11_final_top10.py
"""
import numpy as np
import pandas as pd

import p6_03_watchlist as p63
import p6_10_old_vs_new as p610
from common import OUT, load, out_dir

NB, SEED, MIN_WATCH_M, MIN_WIN_M, TOP = 300, 11, 10, 8, 25
L: list[str] = []


def say(s=""):
    print(s)
    L.append(str(s))


def score(g, side):
    if side == "bat":
        w = g[g.date >= p610.CUT4]
        keep = w.groupby("pid").size().ge(MIN_WIN_M)
        return p610.shrink(w[w.pid.isin(keep[keep].index)], 0.5)
    return p610.bowl(g, 1)


def main():
    av = pd.read_csv(OUT / "phase5" / "availability.csv")
    pos = load("balls").groupby("striker_id").batting_order.median()
    rng = np.random.default_rng(SEED)
    say("# Final top 10 under pressure\n")
    for side, role in [("bat", "batters"), ("bowl", "bowlers")]:
        m = pd.read_csv(OUT / "phase5" / f"main_{role}.csv", index_col=0)
        ex = set(av[(av.list == f"main_{role}") & av.exclude.notna()].pid)
        main_ids = m.index[~m.index.isin(ex)]
        w = p63.pool(role)
        if side == "bat":
            w = w[pos.reindex(w.index) <= p63.MAX_POS]
        g = p610.data(side, main_ids.union(w.index))
        n = g.groupby("pid").size()
        watch_ids = [i for i in w.index if i not in set(main_ids) and n.get(i, 0) >= MIN_WATCH_M]
        g = g[g.pid.isin(main_ids.union(watch_ids))].reset_index(drop=True)
        full = score(g, side)
        # fixture bootstrap
        mids = g.match_id.unique()
        by_m = g.groupby("match_id").indices
        ranks = []
        for _ in range(NB):
            rows = np.concatenate([by_m[x] for x in rng.choice(mids, len(mids))])
            b = g.iloc[rows].copy()
            b["match_id"] = np.arange(len(b))
            ranks.append(score(b, side).rank(ascending=False))
        r = pd.concat(ranks, axis=1).reindex(full.index)
        names = pd.concat([m.name, w.name])
        names = names[~names.index.duplicated()]
        t = pd.DataFrame({"name": names.reindex(full.index), "list": np.where(full.index.isin(main_ids), "main", "watch"),
                          "matches": n.reindex(full.index), "score": full.round(3),
                          "rank_range_90": r.quantile(.05, axis=1).round().astype(int).astype(str) + "-"
                          + r.quantile(.95, axis=1).round().astype(int).astype(str),
                          "top10_in_resamples_%": (100 * r.le(10).mean(axis=1)).round(0)})
        if side == "bat":
            win = g[g.date >= p610.CUT4].groupby("pid").size()
            t.insert(3, "matches_last_4y", win.reindex(t.index))
        t.insert(0, "rank", t.score.rank(ascending=False, method="first").astype(int))
        old = pd.read_csv(OUT / "final" / f"{role}_final_score.csv", index_col="pid").final_rank
        t["main_list_rank"] = old.reindex(t.index).astype("Int64")
        t = t.sort_values("rank")
        t.head(TOP).to_csv(out_dir("final") / f"final_top10_{role}.csv", index_label="pid")
        say(f"## {role.capitalize()} ({len(main_ids)} main + {len(watch_ids)} watch-list players with {MIN_WATCH_M}+ matches)\n```\n"
            + t.head(15).to_string(index=False) + "\n```")
        top_w = t[(t["rank"] <= 15) & (t.list == "watch")]
        say(f"Watch-list players in the combined top 15: {', '.join(top_w.name) if len(top_w) else 'none'}.")
        same = set(t[t["rank"] <= 10].index) == set(old[old <= 10].index)
        say(f"Combined top 10 is {'the same' if same else 'NOT the same'} set as the main-list top 10.\n")
    (out_dir("final") / "16_final_top10.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
