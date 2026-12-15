"""Phase 6e: opponent-strength adjustment (P26, analyst question 2026-11-18: hitting Bumrah should count for more
than hitting a weak bowler).

F treats every ball against the match situation only. Here each ball's rule-adjusted win % added is modelled as
    batting side:  y = batter effect + bowler effect (how much that bowler usually holds batters back) + noise
    bowling side:  y = bowler effect + batter effect (how much that batter usually hurts bowlers) + noise
with ridge regression (one coefficient per player, shrunk towards 0; strength chosen by 5-fold CV grouped by
match). Every player in the data is in the model, so opponents' strength is estimated from all their balls.
Then:
    opponent-adjusted F = F - (sum of the opponents' effects over the player's balls) / matches
so a batter who mostly faced tough bowlers gets credit back, and one who fed on weak bowling loses some.
Regular innings, usable balls, no-results out (same as the final F).
Also: average opponent strength faced (in F units per match), and top-30/40 overlap with F.

Writes outputs/final/opponent_adjusted_{batters,bowlers}.csv and 12_opponent.md.
Run: .venv/bin/python analysis/p6_06_opponent.py
"""
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

import p5_03_wpa_rules as p3
from common import OUT, out_dir

ALPHAS = [30, 100, 300, 1000, 3000]
L: list[str] = []


def say(s=""):
    print(s)
    L.append(str(s))


def design(own, opp):
    """one-hot columns: own players first, then opponents (separate blocks)."""
    o_codes, o_ids = pd.factorize(own)
    p_codes, p_ids = pd.factorize(opp)
    n = len(own)
    X = sparse.hstack([sparse.csr_matrix((np.ones(n), (np.arange(n), o_codes)), shape=(n, len(o_ids))),
                       sparse.csr_matrix((np.ones(n), (np.arange(n), p_codes)), shape=(n, len(p_ids)))]).tocsr()
    return X, o_ids, p_ids


def fit(d, own_col, opp_col):
    X, o_ids, p_ids = design(d[own_col].to_numpy(), d[opp_col].to_numpy())
    y = d.y.to_numpy()
    cv = {}
    for a in ALPHAS:
        err = []
        for tr, te in GroupKFold(5).split(X, y, d.match_id):
            m = Ridge(alpha=a).fit(X[tr], y[tr])
            err.append(((m.predict(X[te]) - y[te]) ** 2).mean())
        cv[a] = np.mean(err)
    best = min(cv, key=cv.get)
    m = Ridge(alpha=best).fit(X, y)
    own = pd.Series(m.coef_[:len(o_ids)], index=o_ids)
    opp = pd.Series(m.coef_[len(o_ids):], index=p_ids)
    return own, opp, best, cv


def main():
    s = p3.balls()
    s = s[s.innings.le(2) & ~s.no_result.fillna(False) & s.usable.fillna(False)]
    av = pd.read_csv(OUT / "phase5" / "availability.csv")
    names = pd.concat([pd.read_csv(OUT / "phase5" / f"{k}.csv", index_col=0).name
                       for k in ["main_batters", "main_bowlers", "watch_batters", "watch_bowlers"]])
    names = names[~names.index.duplicated()]
    out = out_dir("final")
    say("# Opponent-strength adjusted F\n")
    for side, role, own_col, opp_col in [("bat", "batters", "striker_id", "bowler_id"), ("bowl", "bowlers", "bowler_id", "striker_id")]:
        if side == "bat":
            d = s[s.faced & s.use_bat].assign(y=lambda x: 100 * x.wpa * x.boost_bat)
        else:
            d = s[s.use_bowl].assign(y=lambda x: -100 * x.wpa * x.boost_bowl)
        d = d.dropna(subset=["y"])
        own, opp, alpha, cv = fit(d, own_col, opp_col)
        d["opp_eff"] = d[opp_col].map(opp)
        g = d.groupby([own_col, "match_id"]).agg(y=("y", "sum"), o=("opp_eff", "sum")).groupby(level=0)
        t = pd.DataFrame({"F": g.y.mean(), "opp_strength_faced": -g.o.mean(), "matches": g.size()})
        t["F_opp_adjusted"] = t.F + t.opp_strength_faced
        main = pd.read_csv(OUT / "phase5" / f"main_{role}.csv", index_col=0).index
        watch = pd.read_csv(OUT / "phase5" / f"watch_{role}.csv", index_col=0).index
        ex = set(av[av.list.isin([f"main_{role}", f"watch_{role}"]) & av.exclude.notna()].pid)
        t = t[t.index.isin(main.union(watch)) & ~t.index.isin(ex)].copy()
        t.insert(0, "name", names.reindex(t.index))
        t["in_main"] = t.index.isin(main)
        mt = t[t.in_main]
        t["rank_F_main"] = mt.F.rank(ascending=False)
        t["rank_adj_main"] = mt.F_opp_adjusted.rank(ascending=False)
        t.round(3).to_csv(out / f"opponent_adjusted_{role}.csv")
        say(f"## {role.capitalize()}\nRidge strength (alpha) chosen by grouped CV: {alpha} "
            f"(CV error {', '.join(f'{a}: {v:.3f}' for a, v in cv.items())}).")
        say(f"Spread of opponent strength faced (main list, F units per match): "
            f"10th pct {mt.opp_strength_faced.quantile(.1):+.2f}, median {mt.opp_strength_faced.median():+.2f}, "
            f"90th pct {mt.opp_strength_faced.quantile(.9):+.2f}  (positive = faced tougher opponents than average).")
        say("Main list, F vs opponent-adjusted F: rank agreement "
            f"{mt.F.corr(mt.F_opp_adjusted, method='spearman'):.2f}; " + ", ".join(
                f"top{k} same {len(set(mt.F.nlargest(k).index) & set(mt.F_opp_adjusted.nlargest(k).index))}/{k}" for k in (10, 30, 40)))
        mv = t[t.in_main & ((t.rank_F_main <= 40) | (t.rank_adj_main <= 40))].assign(move=lambda x: x.rank_F_main - x.rank_adj_main)
        say("Biggest movers (main list, top 40 either way):\n```\n" + mv.reindex(mv.move.abs().sort_values(ascending=False).index).head(10)[
            ["name", "F", "opp_strength_faced", "F_opp_adjusted", "rank_F_main", "rank_adj_main"]].round(2).to_string(index=False) + "\n```")
        tough = own.sort_values().head(8) if side == "bowl" else opp.sort_values().head(8)
        lab = "Toughest bowlers to bat against (bowler effect, F units per ball)" if side == "bat" else "Batters bowlers found hardest (batter effect)"
        if side == "bowl":
            tough = opp.sort_values().head(8)
        say(f"{lab}: " + ", ".join(f"{names.get(i, i)} {v:+.3f}" for i, v in tough.items()) + "\n")
    (out / "12_opponent.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
