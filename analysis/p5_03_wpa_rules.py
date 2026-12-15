"""Phase 5c: how the pressure rules (P10-P15) carry over if we rank by win probability added (method F).

Raw WPA already contains leverage (P10): a ball's win-probability swing is big exactly when leverage is big.
But the extra rules (P11 knockout/debut x1.5, P12 powerplay-dots floors, P13 debut-bowler floor, P15 cap 15)
live in the pressure weights, which raw WPA ignores. This script tests a rule-adjusted WPA:

    rule_boost = min(pw, 15) / li     (= 1 on ordinary balls; 1.5 for knockout/debut; floor-ratio for floors)
    wpa_rules  = wpa * rule_boost

so leverage is not counted twice. It reports how many balls each rule touches, how chase vs first innings
differ (data behind "F favours chases"), and raw F vs rule-adjusted F (reliability, rank agreement, top 10).

Writes outputs/phase5/03_wpa_rules.md.
Run: .venv/bin/python analysis/p5_03_wpa_rules.py
"""
import numpy as np
import pandas as pd

from common import OUT, load, out_dir

CAP = 15
L: list[str] = []


def say(s=""):
    print(s)
    L.append(str(s))


def balls():
    keys = ["match_id", "innings", "innings_ball_num"]
    s = pd.read_csv(OUT / "phase2" / "match_state.csv", low_memory=False,
                    usecols=keys + ["match_date", "faced", "use_bat", "use_bowl", "no_result"])
    pw = pd.read_csv(OUT / "phase3" / "pressure_weights.csv")
    s = s.merge(pw, on=keys)
    s = s.merge(pd.read_csv(OUT / "phase3" / "wp_leverage.csv", usecols=keys + ["wpa"]), on=keys, how="left")
    s["wpa"] = s.wpa.fillna(0)
    li = s.li.where(s.li > 0)
    s["boost_bat"] = (s.pw_bat.clip(upper=CAP) / li).fillna(1)
    s["boost_bowl"] = (s.pw_bowl.clip(upper=CAP) / li).fillna(1)
    s["real"] = s.usable.fillna(False) | s.no_result
    return s


def per_match(s, side):
    if side == "bat":
        d = s[s.faced & s.use_bat & s.real].assign(pid=s.striker_id, raw=s.wpa, adj=s.wpa * s.boost_bat)
    else:
        d = s[s.use_bowl & s.real].assign(pid=s.bowler_id, raw=-s.wpa, adj=-s.wpa * s.boost_bowl)
    return d.groupby(["pid", "match_id"]).agg(raw=("raw", "sum"), adj=("adj", "sum"),
                                              date=("match_date", "first")).reset_index()


def per_player(g):
    t = g.groupby("pid").agg(raw=("raw", "sum"), adj=("adj", "sum"), m=("match_id", "nunique"))
    return pd.DataFrame({"F_raw": 100 * t.raw / t.m, "F_rules": 100 * t.adj / t.m})


def reliability(g):
    g = g.sort_values(["pid", "date"]).copy()
    g["half"] = g.groupby("pid").cumcount() % 2
    a, b = per_player(g[g.half == 0]), per_player(g[g.half == 1])
    out = {}
    for c in a.columns:
        r = a[c].corr(b[c], method="spearman")
        out[c] = (round(float(r), 2), round(float(2 * r / (1 + r)), 2))
    return out


def main():
    s = balls()
    out = out_dir("phase5")
    names = load("mapping").drop_duplicates("player_id").set_index("player_id").player_name
    u = s[s.real & s.usable.fillna(False)]

    say("# Pressure rules under win probability added (method F)\n")
    say("## 1. How often each rule fires (usable balls)\n")
    n = len(u)
    rows = {"knockout x1.5 (P11)": u.f_knockout, "debut batter first 10 balls (P11 d2)": u.f_debut_bat,
            "powerplay dots, big chase floor 1.5 (P12)": u.f_pp_big, "powerplay dots, gentle floor 1.0 (P12)": u.f_pp_gentle,
            "debut bowler smashed floor (P13)": u.f_debut_bowl,
            "weight above cap 15 (P15)": (u.pw_bat > CAP) | (u.pw_bowl > CAP)}
    t = pd.DataFrame({"balls": {k: int(v.sum()) for k, v in rows.items()}})
    t["% of balls"] = (100 * t.balls / n).round(2)
    t["actually changes weight"] = {k: int((v & ((u.boost_bat != 1) | (u.boost_bowl != 1))).sum()) for k, v in rows.items()}
    say("```\n" + t.to_string() + f"\n```\nTotal usable balls: {n:,}\n")

    say("## 2. First innings vs chase (why F leans to chases)\n")
    c = u.groupby("innings").agg(mean_leverage=("li", "mean"), mean_abs_wpa_pct=("wpa", lambda x: 100 * x.abs().mean()),
                                 share_high_pressure=("li", lambda x: 100 * (x >= 1.5).mean()))
    c = c.loc[[1, 2]].rename(index={1: "1st innings", 2: "chase"}).round(2)
    say("```\n" + c.to_string() + "\n```\n")
    last5 = u[u.innings.isin([1, 2])].copy()

    say("## 3. Raw F vs rule-adjusted F (main list)\n")
    for side, f in [("bat", "main_batters"), ("bowl", "main_bowlers")]:
        ids = pd.read_csv(OUT / "phase5" / f"{f}.csv", index_col=0).index
        g = per_match(s, side)
        g = g[g.pid.isin(ids)]
        p = per_player(g).loc[ids]
        rel = reliability(g)
        rho = p.F_raw.corr(p.F_rules, method="spearman")
        p.insert(0, "name", p.index.map(names))
        p["rank_raw"] = p.F_raw.rank(ascending=False).astype(int)
        p["rank_rules"] = p.F_rules.rank(ascending=False).astype(int)
        say(f"### {f.split('_')[1].capitalize()} ({len(p)})\n")
        say(f"Reliability (split-half, full-length): raw {rel['F_raw']}, with rules {rel['F_rules']}. "
            f"Rank agreement raw vs rules: {rho:.2f}. Overlap raw vs rules: "
            + ", ".join(f"top{k} {len(set(p.F_raw.nlargest(k).index) & set(p.F_rules.nlargest(k).index))}/{k}" for k in (10, 20, 30, 40)) + ".\n")
        say("```\n" + p.sort_values("F_rules", ascending=False).head(12).round(2).to_string() + "\n```")
        mv = (p.rank_raw - p.rank_rules)
        big = p.loc[mv.abs().nlargest(5).index, ["name", "rank_raw", "rank_rules"]]
        say("Biggest movers:\n```\n" + big.to_string() + "\n```\n")
    (out / "03_wpa_rules.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()


# ---- Part 4: should the other methods (A, B, D, E, G) count a little next to rule-adjusted F? ----
def blends():
    import p5_02_ranking_options as p2
    s2, s3 = p2.balls(), balls()
    L.append("\n## 4. Small blends: 80% F with rules + 20% another method\n")
    print(L[-1])
    rows = {}
    for side, f in [("bat", "main_batters"), ("bowl", "main_bowlers")]:
        ids = pd.read_csv(OUT / "phase5" / f"{f}.csv", index_col=0).index
        g = p2.per_match(s2, side).merge(per_match(s3, side)[["pid", "match_id", "adj"]], on=["pid", "match_id"], how="left")
        g = g[g.pid.isin(ids)].fillna({"adj": 0})

        def score(h):
            o = p2.methods(h)
            o["F_rules"] = 100 * h.groupby("pid").adj.sum() / h.groupby("pid").match_id.nunique()
            z = lambda x: (x - x.mean()) / x.std()
            out = {"F_rules alone": o.F_rules}
            for c, sign in [("A_pressure_level", 1), ("B_blend_pressure_normal", 1), ("D_consistency_%", 1),
                            ("E_total_pressure_impact", 1), ("G_failure_rate_%", -1)]:
                out[f"80% F + 20% {c[0]}"] = 0.8 * z(o.F_rules) + 0.2 * sign * z(o[c])
                out[f"80% F + 20% {c[0]}"].name = c
            return pd.DataFrame(out)
        g = g.sort_values(["pid", "date"]).copy()
        g["half"] = g.groupby("pid").cumcount() % 2
        a, b, full = score(g[g.half == 0]), score(g[g.half == 1]), score(g).loc[ids]
        for c in a.columns:
            r = a[c].corr(b[c], method="spearman")
            rows.setdefault(c, {})[f"{side} reliab."] = round(float(2 * r / (1 + r)), 2)
            for k in (10, 20, 30, 40):
                rows[c][f"{side} top{k} kept"] = len(set(full["F_rules alone"].nlargest(k).index) & set(full[c].nlargest(k).index))
        shortlist_shifts(side, full)
    say("Players kept in each top-k vs F with rules alone:\n```\n" + pd.DataFrame(rows).T.to_string() + "\n```")


def shortlist_shifts(side, full):
    """Who enters/leaves the top 30 under each blend, compared with F with rules alone."""
    names = load("mapping").drop_duplicates("player_id").set_index("player_id").player_name
    base = full["F_rules alone"].rank(ascending=False)
    base30 = set(full["F_rules alone"].nlargest(30).index)
    say(f"\n{side}: changes to the top 30 (rank under F with rules in brackets)")
    for c in full.columns[1:]:
        top = set(full[c].nlargest(30).index)
        inn = ", ".join(f"{names.get(i, i)} ({int(base[i])})" for i in top - base30) or "-"
        out = ", ".join(f"{names.get(i, i)} ({int(base[i])})" for i in base30 - top) or "-"
        say(f"- {c}: IN {inn} | OUT {out}")


if __name__ == "__main__":
    blends()
    (out_dir("phase5") / "03_wpa_rules.md").write_text("\n".join(L))


# ---- Part 5 (user request 2026-11-18): consistency D and combination I, built on rule-adjusted F,
#      after the P22 exclusions; judged on reliability AND overlap with F at top 10/20/30/40. ----
MIXES = {"F with rules": {"F": 1},
         "D+F 50/50": {"F": .5, "D": .5},
         "D+F 70/30": {"F": .7, "D": .3},
         "I = A+D+F equal": {"F": 1 / 3, "D": 1 / 3, "A": 1 / 3},
         "I weighted F 50, D 25, A 25": {"F": .5, "D": .25, "A": .25},
         "D alone": {"D": 1}}


def mixes():
    import p5_02_ranking_options as p2
    avail = pd.read_csv(OUT / "phase5" / "availability.csv")
    s2, s3 = p2.balls(), balls()
    names = load("mapping").drop_duplicates("player_id").set_index("player_id").player_name
    say("\n## 5. D and I built on F with rules (after P22 exclusions)\n")
    rows = {}
    for side, f in [("bat", "main_batters"), ("bowl", "main_bowlers")]:
        ex = set(avail[(avail.list == f) & avail.exclude.notna()].pid)
        ids = pd.read_csv(OUT / "phase5" / f"{f}.csv", index_col=0).index
        ids = ids[~ids.isin(ex)]
        g = p2.per_match(s2, side).merge(per_match(s3, side)[["pid", "match_id", "adj"]], on=["pid", "match_id"], how="left")
        g = g[g.pid.isin(ids)].fillna({"adj": 0})

        def score(h):
            o = p2.methods(h)
            comp = {"F": 100 * h.groupby("pid").adj.sum() / h.groupby("pid").match_id.nunique(),
                    "D": o["D_consistency_%"], "A": o.A_pressure_level}
            z = {k: (v - v.mean()) / v.std() for k, v in comp.items()}
            return pd.DataFrame({m: sum(w * z[k] for k, w in ws.items()) for m, ws in MIXES.items()})
        g = g.sort_values(["pid", "date"]).copy()
        g["half"] = g.groupby("pid").cumcount() % 2
        a, b, full = score(g[g.half == 0]), score(g[g.half == 1]), score(g).loc[ids]
        for c in MIXES:
            r = a[c].corr(b[c], method="spearman")
            rows.setdefault(c, {})[f"{side} reliab."] = round(float(2 * r / (1 + r)), 2)
            for k in (10, 20, 30, 40):
                rows[c][f"{side} top{k}"] = len(set(full["F with rules"].nlargest(k).index) & set(full[c].nlargest(k).index))
        tops = {c: [names[i] for i in full[c].nlargest(10).index] for c in ["F with rules", "D+F 70/30", "I = A+D+F equal"]}
        say(f"{side} top 10:\n```\n" + pd.DataFrame(tops, index=range(1, 11)).to_string() + "\n```")
        base30 = set(full["F with rules"].nlargest(30).index)
        rk = full["F with rules"].rank(ascending=False)
        for c in ["D+F 70/30", "I = A+D+F equal"]:
            top = set(full[c].nlargest(30).index)
            say(f"- {side} top 30, {c}: IN " + (", ".join(f"{names[i]} ({int(rk[i])})" for i in top - base30) or "-")
                + " | OUT " + (", ".join(f"{names[i]} ({int(rk[i])})" for i in base30 - top) or "-"))
    say("\nReliability (full-length) and players in common with F with rules at each top-k:\n```\n"
        + pd.DataFrame(rows).T.to_string() + "\n```")


if __name__ == "__main__":
    mixes()
    (out_dir("phase5") / "03_wpa_rules.md").write_text("\n".join(L))
