"""Phase 6h: batter ranking score (P29, analyst 2026-11-18): last 4 years, half-strength shrinkage.

Score = F with rules on matches since 18 Nov 2022 (regular innings, no-results out), shrunk at half strength:
    trust_half = 1 - 0.5 * (1 - trust),  trust = tau / (tau + var_i / n_i)  (each batter's own match variance)
Fitted on the main eligible pool (P22b). Batters need 8+ matches in the window to be ranked (others listed last).
Tests (T31): repeatability 0.430 vs 0.388 for all-years observed F.

Writes outputs/final/batters_final_score.csv.
Run: .venv/bin/python analysis/p6_09_batter_final.py
"""
import pandas as pd

import p5_03_wpa_rules as p3
from common import OUT, out_dir

CUT, MIN_M, STRENGTH = "2022-11-18", 8, 0.5


def window_matches(ids):
    s = p3.balls()
    s = s[s.innings.le(2) & ~s.no_result.fillna(False)]
    g = p3.per_match(s, "bat")
    return g[g.pid.isin(ids) & (g.date >= CUT)]


def half_shrunk(g):
    t = (100 * g.adj).groupby(g.pid).agg(["mean", "var", "count"])
    t = t[t["count"] >= MIN_M]
    noise = t["var"] / t["count"]
    tau = max(0.0, t["mean"].var() - noise.mean())
    trust = 1 - STRENGTH * (1 - tau / (tau + noise))
    return pd.DataFrame({"F_4y": t["mean"], "matches_4y": t["count"], "trust_half": trust,
                         "half_shrunk_F_4y": t["mean"].mean() + trust * (t["mean"] - t["mean"].mean())})


def main():
    av = pd.read_csv(OUT / "phase5" / "availability.csv")
    m = pd.read_csv(OUT / "phase5" / "main_batters.csv", index_col=0)
    ex = set(av[(av.list == "main_batters") & av.exclude.notna()].pid)
    ids = m.index[~m.index.isin(ex)]
    t = half_shrunk(window_matches(ids)).reindex(ids)
    t.insert(0, "name", m.name.reindex(ids))
    t["final_rank"] = t.half_shrunk_F_4y.rank(ascending=False, na_option="bottom").astype(int)
    t = t.sort_values("final_rank")
    t.round(3).to_csv(out_dir("final") / "batters_final_score.csv", index_label="pid")
    print(f"{len(t)} eligible; {t.F_4y.isna().sum()} with < {MIN_M} matches since {CUT} (ranked last)")
    print(t.head(15).round(2).to_string())


if __name__ == "__main__":
    main()
