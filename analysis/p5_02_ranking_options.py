"""Phase 5b: compare candidate ranking methods before choosing one (decision P19).

Main-list players only (250+ balls, active 2025/26). For each method: its top 10, and its split-half
reliability (rank players on odd matches, then on even matches; correlation = how much is skill, not luck).

Methods
  A  pressure level: pressure-weighted runs above expected per 100 balls (weights capped at 15)
  B  blend of pressure level and normal level (50/50)
  C  high-pressure balls only: runs above expected per 100 balls on balls with pressure weight >= 1.5
  D  consistency: share of high-pressure matches (pressure weight sum >= 10) where the player beat expected
  E  total pressure impact: sum of pressure-weighted runs above expected (rewards doing it often)
  F  win probability added per match (the actual swing in win chance the player caused)
  G  failure rate: share of high-pressure matches with a clearly bad outcome (lower = more reliable)
  H  combination: average of standardised A and F
  I  combination: average of standardised A, D and F
Shrinkage for the comparison is simple: each player's number is pulled towards the average by a
fixed pseudo-count (k = 30 balls or 5 matches), so small samples cannot top the list on luck alone.

Writes outputs/phase5/02_ranking_options.md and ranking_options_{batters,bowlers}.csv.
Run: .venv/bin/python analysis/p5_02_ranking_options.py
"""
import numpy as np
import pandas as pd

from common import OUT, load, out_dir

CAP, HP_W, HP_MATCH = 15, 1.5, 10
K_BALLS, K_MATCHES = 30, 5
L: list[str] = []


def say(s=""):
    s = str(s)
    print(s)
    L.append(s)


def balls():
    keys = ["match_id", "innings", "innings_ball_num"]
    s = pd.read_csv(OUT / "phase2" / "match_state.csv", low_memory=False,
                    usecols=keys + ["match_date", "faced", "use_bat", "use_bowl", "no_result"])
    s = s.merge(pd.read_csv(OUT / "phase4" / "ball_values.csv"), on=keys)
    s = s.merge(pd.read_csv(OUT / "phase3" / "pressure_weights.csv", usecols=keys + ["usable"]), on=keys)
    s = s.merge(pd.read_csv(OUT / "phase3" / "wp_leverage.csv", usecols=keys + ["wpa"]), on=keys, how="left")
    s["real"] = s.usable.fillna(False) | s.no_result
    return s


def per_match(s, side):
    if side == "bat":
        d = s[s.faced & s.use_bat & s.real].assign(pid=s.striker_id, v=s.val_bat, w=s.pw_bat, wpa=s.wpa)
    else:
        d = s[s.use_bowl & s.real].assign(pid=s.bowler_id, v=s.val_bowl, w=s.pw_bowl, wpa=-s.wpa)
    d = d.assign(w=d.w.fillna(0).clip(upper=CAP), wpa=d.wpa.fillna(0))
    d["wv"] = d.w * d.v
    d["hp"] = (d.w >= HP_W).astype(int)
    d["hpv"] = d.v * d.hp
    return d.groupby(["pid", "match_id"]).agg(n=("v", "size"), sv=("v", "sum"), sw=("w", "sum"), swv=("wv", "sum"),
                                              nhp=("hp", "sum"), shp=("hpv", "sum"), wpa=("wpa", "sum"),
                                              date=("match_date", "first")).reset_index()


def methods(g):
    t = g.groupby("pid").agg(n=("n", "sum"), sv=("sv", "sum"), sw=("sw", "sum"), swv=("swv", "sum"),
                             nhp=("nhp", "sum"), shp=("shp", "sum"), wpa=("wpa", "sum"), m=("match_id", "nunique"))
    hp = g[g.sw >= HP_MATCH].assign(win=lambda x: x.swv > 0, fail=lambda x: x.swv / x.sw < -0.5)
    h = hp.groupby("pid").agg(hm=("win", "size"), wins=("win", "sum"), fails=("fail", "sum"))
    t = t.join(h).fillna({"hm": 0, "wins": 0, "fails": 0})
    mu_n, mu_p = t.sv.sum() / t.n.sum(), t.swv.sum() / t.sw.sum()
    mu_hp = t.shp.sum() / max(t.nhp.sum(), 1)
    p_win, p_fail = t.wins.sum() / max(t.hm.sum(), 1), t.fails.sum() / max(t.hm.sum(), 1)
    o = pd.DataFrame(index=t.index)
    normal = 100 * (t.sv + K_BALLS * mu_n) / (t.n + K_BALLS)
    o["A_pressure_level"] = 100 * (t.swv + K_BALLS * mu_p) / (t.sw + K_BALLS)
    o["B_blend_pressure_normal"] = (o.A_pressure_level + normal) / 2
    o["C_high_pressure_only"] = 100 * (t.shp + K_BALLS * mu_hp) / (t.nhp + K_BALLS)
    o["D_consistency_%"] = 100 * (t.wins + K_MATCHES * p_win) / (t.hm + K_MATCHES)
    o["E_total_pressure_impact"] = t.swv
    o["F_wpa_per_match"] = 100 * t.wpa / t.m
    o["G_failure_rate_%"] = 100 * (t.fails + K_MATCHES * p_fail) / (t.hm + K_MATCHES)
    z = lambda x: (x - x.mean()) / x.std()
    o["H_combo_A+F"] = (z(o.A_pressure_level) + z(o.F_wpa_per_match)) / 2
    o["I_combo_A+D+F"] = (z(o.A_pressure_level) + z(o["D_consistency_%"]) + z(o.F_wpa_per_match)) / 3
    return o


def reliability(g, ids):
    g = g[g.pid.isin(ids)].sort_values(["pid", "date"]).copy()
    g["half"] = g.groupby("pid").cumcount() % 2
    a, b = methods(g[g.half == 0]), methods(g[g.half == 1])
    r = {c: a[c].corr(b[c], method="spearman") for c in a.columns}
    return {c: (v, 2 * v / (1 + v) if v > -1 else np.nan) for c, v in r.items()}


def main():
    s = balls()
    names = load("mapping").drop_duplicates("player_id").set_index("player_id").player_name
    out = out_dir("phase5")
    say("# Ranking options compared (main list, supplied data)\n")
    say("Reliability = split-half rank correlation (odd vs even matches), with full-length estimate in brackets. "
        "Higher = more of the method is skill, less is luck. For G lower values are better.\n")
    for side, f in [("bat", "main_batters"), ("bowl", "main_bowlers")]:
        ids = pd.read_csv(OUT / "phase5" / f"{f}.csv", index_col=0).index
        g = per_match(s, side)
        o = methods(g).loc[ids]
        rel = reliability(g, ids)
        o.insert(0, "name", o.index.map(names))
        o.to_csv(out / f"ranking_options_{f.split('_')[1]}.csv")
        say(f"## {f.split('_')[1].capitalize()} ({len(o)} players)\n")
        say("```\n" + pd.DataFrame({m: {"split-half r": v[0], "full-length": v[1]} for m, v in rel.items()}).T.round(2).to_string() + "\n```")
        tops = {}
        for c in o.columns[1:]:
            asc = c.startswith("G_")
            tops[c] = o.sort_values(c, ascending=asc).name.head(10).tolist()
        say("Top 10 by each method:\n```\n" + pd.DataFrame(tops, index=range(1, 11)).to_string() + "\n```")
        rk = o.iloc[:, 1:].rank(ascending=False)
        rk["G_failure_rate_%"] = o["G_failure_rate_%"].rank()
        say("How similar the methods' full rankings are (Spearman):\n```\n" + rk.corr(method="spearman").round(2).to_string() + "\n```\n")
    (out / "02_ranking_options.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
