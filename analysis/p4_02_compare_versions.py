"""Compare the two data versions (P6b): supplied data only vs supplied + external T20 leagues.

1. Model accuracy, out-of-sample, measured on the SAME balls (supplied balls) so the comparison is fair:
   win probability (Phase 3) and expected-outcome models (Phase 4).
2. Rankings: how the top-20 batters and bowlers change. Score = equal blend of standardised pressure level
   and delta (P16), with pressure weights capped at 15 (P15). Bounce-back (P14b) and shrinkage come in
   Phase 5, league weights and eligibility are still pending, so these lists are a comparison, not picks.
   Pool (display only, P5 pending): our players with 500+ balls in the supplied data, same pool in both versions.

Needs both versions built: RR_DATA=supplied and RR_DATA=combined runs of p2_01 -> p3_02 -> p3_03 -> p4_01.
Writes outputs/compare/01_versions.md and top20_batters.csv / top20_bowlers.csv.
Run: .venv/bin/python analysis/p4_02_compare_versions.py
"""
import numpy as np
import pandas as pd

from common import OUT

V = {"supplied": OUT, "combined": OUT / "combined"}
POOL_MIN_BALLS = 500
L: list[str] = []


def say(s=""):
    s = str(s)
    print(s)
    L.append(s)


def z(x):
    return (x - x.mean()) / x.std()


def score(t, pool):
    t = t.loc[t.index.intersection(pool)].copy()
    t["score"] = z(t.pressure_x100_cap15) + z(t.delta_x100_cap15)
    t["rank"] = t.score.rank(ascending=False, method="first").astype(int)
    return t


def main():
    out = OUT / "compare"
    out.mkdir(parents=True, exist_ok=True)
    say("# Supplied-only vs combined (supplied + external T20 leagues)\n")

    say("## 1. Model accuracy on the same supplied balls (out-of-sample, lower log loss = better)\n")
    wp = {k: pd.read_csv(p / "phase3" / "wp_cv.csv") for k, p in V.items()}
    rows = []
    for inn in [1, 2]:
        for k in V:
            w = wp[k][wp[k].innings.astype(str) == str(inn)]
            r = w[w.model == "backwards + calibrated (chosen), supplied balls only"].iloc[0]
            rows.append({"model": f"win probability, innings {inn}", "version": k, "log_loss": r.log_loss, "brier": r.brier, "auc": r.auc})
    ex = {k: pd.read_csv(p / "phase4" / "expected_model_cv.csv") for k, p in V.items()}
    for k in V:
        e = ex[k][ex[k].subset == "supplied balls only"]
        for r in e.itertuples():
            rows.append({"model": f"expected {r.outcome} ({r.metric})", "version": k, "log_loss": r.model})
    acc = pd.DataFrame(rows).pivot_table(index="model", columns="version", values="log_loss", sort=False)
    acc["change_%"] = 100 * (acc.combined - acc.supplied) / acc.supplied
    say("```\n" + acc.round(4).to_string() + "\n```")
    say("Negative change = the combined model predicts supplied matches better.\n")

    for side in ["batters", "bowlers"]:
        t = {k: pd.read_csv(p / "phase4" / f"{side}.csv", index_col=0) for k, p in V.items()}
        sup = t["supplied"]
        pool = sup.index[(sup.index > 0) & (sup.balls >= POOL_MIN_BALLS)]
        s, c = score(t["supplied"], pool), score(t["combined"], pool)
        j = s[["name", "balls", "pressure_x100_cap15", "delta_x100_cap15", "rank"]].merge(
            c[["balls", "pressure_x100_cap15", "delta_x100_cap15", "rank"]], left_index=True, right_index=True,
            how="left", suffixes=("", "_comb"))
        j["rank_change"] = j["rank"] - j["rank_comb"]
        j = j.rename(columns={"balls": "balls_supplied", "balls_comb": "balls_combined"})
        say(f"## 2. {side.capitalize()}: {len(pool)} players with {POOL_MIN_BALLS}+ supplied balls\n")
        say(f"- League balls added: median {int((j.balls_combined - j.balls_supplied).median())} per player "
            f"(median total grows from {int(j.balls_supplied.median())} to {int(j.balls_combined.median())}).")
        say(f"- Rank correlation between versions (Spearman): {j['rank'].corr(j.rank_comb, method='spearman'):.3f}")
        both = ((j['rank'] <= 20) & (j.rank_comb <= 20)).sum()
        say(f"- Top-20 overlap: {both} of 20 players are in both top-20s; top-10 overlap: "
            f"{((j['rank'] <= 10) & (j.rank_comb <= 10)).sum()} of 10.")
        cols = ["name", "balls_supplied", "balls_combined", "rank", "rank_comb", "rank_change",
                "pressure_x100_cap15", "pressure_x100_cap15_comb", "delta_x100_cap15", "delta_x100_cap15_comb"]
        top = j[(j['rank'] <= 20) | (j.rank_comb <= 20)].sort_values("rank_comb")
        say("Top-20 in either version (sorted by combined rank):\n```\n" + top[cols].round(1).to_string() + "\n```")
        top[cols].to_csv(out / f"top20_{side}.csv")
        # players outside the supplied pool who reach 500 balls only with league data
        cb = t["combined"]
        newcomers = cb[(cb.index > 0) & (cb.balls >= POOL_MIN_BALLS) & ~cb.index.isin(pool)]
        say(f"- Our players who reach {POOL_MIN_BALLS}+ balls only once league balls are added: {len(newcomers)} "
            f"(they are not in the pool above; eligibility is decision P5).")
        if len(newcomers):
            nc = newcomers.assign(supplied_balls=newcomers.index.map(sup.balls).fillna(0).astype(int))
            say("```\n" + nc.sort_values("pressure_x100_cap15", ascending=False)[
                ["name", "supplied_balls", "balls", "pressure_x100_cap15", "delta_x100_cap15"]].head(12).round(1).to_string() + "\n```")
        say("")
    (out / "01_versions.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
