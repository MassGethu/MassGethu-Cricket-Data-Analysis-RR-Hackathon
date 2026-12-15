"""Phase 6l: deep dive on named players (analyst 2026-11-18): Phil Salt, Abhishek Sharma, Taskin Ahmed.

Same balls as the final F (regular innings, usable, no-results out). Batters on the last 4 years (score window),
bowlers on all years (score window).
1. Who they did it against. Opponent strength comes from the ridge model of p6_06 (alpha fixed at 300, the value
   grouped CV chose there): each bowler's effect on batters and each batter's effect on bowlers.
   'Tough' opponent = top quarter by that effect among opponents with 300+ balls in the data.
   Team strength = ball-weighted average effect of the players a team fielded (batting side for bowlers' opponents,
   bowling side for batters' opponents), ranked among teams with 1,000+ balls.
   Compared with the rest of the role's final top 10 (+ Krunal Pandya, Abrar Ahmed, Nathan Ellis for bowlers).
2. Where the value comes from: competition type, season, innings, phase (batters), opponent team.

Writes outputs/final/18_deep_dive.md and deep_dive_opponents_{batters,bowlers}.csv.
Run: .venv/bin/python analysis/p6_13_deep_dive.py
"""
import pandas as pd

import p5_03_wpa_rules as p3
import p6_06_opponent as p66
from common import OUT, load, out_dir

FOCUS = {"bat": ["Phil Salt", "Abhishek Sharma"], "bowl": ["Taskin Ahmed"]}
EXTRA = {"bat": [], "bowl": ["Krunal Pandya", "Abrar Ahmed", "Nathan Ellis"]}
CUT4, PRESS, MIN_OPP_BALLS, MIN_TEAM_BALLS = "2022-11-18", 1.5, 300, 1000
L: list[str] = []


def say(s=""):
    print(s)
    L.append(str(s))


def balls():
    keys = ["match_id", "innings", "innings_ball_num"]
    s = p3.balls()
    s = s[s.innings.le(2) & ~s.no_result.fillna(False) & s.usable.fillna(False)]
    ms = pd.read_csv(OUT / "phase2" / "match_state.csv", low_memory=False,
                     usecols=keys + ["runs", "conceded", "legal", "batting_team_id", "bowling_team_id", "ctype", "phase"])
    return s.merge(ms, on=keys)


def main():
    p66.ALPHAS = [300]
    s = balls()
    names = load("mapping").drop_duplicates("player_id").set_index("player_id").player_name
    teams = load("teams").drop_duplicates("team_id").set_index("team_id").team_name
    say("# Deep dive: Phil Salt, Abhishek Sharma, Taskin Ahmed\n")
    for side, role, own, opp, team_opp in [("bat", "batters", "striker_id", "bowler_id", "bowling_team_id"),
                                           ("bowl", "bowlers", "bowler_id", "striker_id", "batting_team_id")]:
        if side == "bat":
            d = s[s.faced & s.use_bat].assign(y=lambda x: 100 * x.wpa * x.boost_bat, pw=lambda x: x.pw_bat)
        else:
            d = s[s.use_bowl].assign(y=lambda x: -100 * x.wpa * x.boost_bowl, pw=lambda x: x.pw_bowl)
        d = d.dropna(subset=["y"])
        _, eff, _, _ = p66.fit(d, own, opp)          # opponent effect: negative = harder for the player
        n_opp = d.groupby(opp).size()
        eff_ok = eff[n_opp.reindex(eff.index).fillna(0) >= MIN_OPP_BALLS]
        tough = set(eff_ok[eff_ok <= eff_ok.quantile(.25)].index)
        d["opp_eff"] = d[opp].map(eff)
        team_str = d.groupby(team_opp).agg(eff=("opp_eff", "mean"), n=("opp_eff", "size"))
        team_str = team_str[team_str.n >= MIN_TEAM_BALLS]
        team_str["toughness_rank"] = team_str.eff.rank().astype(int)   # 1 = hardest
        say(f"## {role.capitalize()}\n'Tough' = top quarter of {len(eff_ok)} opponents with {MIN_OPP_BALLS}+ balls "
            f"({len(tough)} players). Team toughness ranked among {len(team_str)} teams with {MIN_TEAM_BALLS}+ balls (1 = hardest).\n")
        if side == "bat":
            d = d[d.match_date >= CUT4]
        top = pd.read_csv(OUT / "final" / f"final_top10_{role}.csv", index_col="pid")
        ids = list(top[top["rank"] <= 10].index) + [names[names == n].index[0] for n in EXTRA[side]]
        ids += [names[names == n].index[0] for n in FOCUS[side] if names[names == n].index[0] not in ids]
        rows = {}
        for i in ids:
            x = d[d[own] == i]
            t, p = x[opp].isin(tough), x.pw >= PRESS
            rate = (lambda v: 100 * v.runs.sum() / len(v)) if side == "bat" else (lambda v: 6 * v.conceded.sum() / v.legal.sum())
            lab = "SR" if side == "bat" else "economy"
            rows[names.get(i, i)] = {
                "final_rank": top["rank"].get(i, pd.NA), "balls": len(x),
                "%_balls_vs_tough": round(100 * t.mean()), "%_pressure_balls_vs_tough": round(100 * t[p].mean()),
                "avg_opp_strength": round(-x.opp_eff.mean() * 100, 2),
                f"{lab}_vs_tough": round(rate(x[t]), 1), f"{lab}_vs_others": round(rate(x[~t]), 1),
                "value_per_100_balls_vs_tough": round(100 * x[t].y.mean(), 1),
                "value_per_100_balls_vs_others": round(100 * x[~t].y.mean(), 1),
                "pressure_value_vs_tough": round(100 * x[t & p].y.mean(), 1),
                "pressure_value_vs_others": round(100 * x[~t & p].y.mean(), 1)}
        r = pd.DataFrame(rows).T
        r.to_csv(out_dir("final") / f"deep_dive_opponents_{role}.csv")
        say("Against tough opponents vs everyone else (avg_opp_strength: higher = tougher opponents on average; "
            "value = rule-adjusted win % added per 100 balls)\n```\n" + r.to_string() + "\n```\n")
        g = d.groupby([own, "match_id"]).agg(F=("y", "sum"), date=("match_date", "first"), comp=("ctype", "first"),
                                             inn=("innings", "first"), team=(team_opp, "first")).reset_index()
        pool_season = g.assign(yr=g.date.str[:4]).groupby("yr").F.mean()
        for nm in FOCUS[side]:
            i = names[names == nm].index[0]
            x, gx = d[d[own] == i], g[g[own] == i].assign(yr=lambda v: v.date.str[:4])
            say(f"### {nm} (final rank {top['rank'].get(i, '-')})")
            say("By competition:\n```\n" + gx.groupby("comp").F.agg(matches="size", F_per_match="mean").round(2).to_string() + "\n```")
            ss = gx.groupby("yr").F.agg(matches="size", F_per_match="mean")
            ss["all_players_F_per_match"] = pool_season.reindex(ss.index)
            say("By season:\n```\n" + ss.round(2).to_string() + "\n```")
            say("By innings (1 = setting, 2 = chasing):\n```\n" + gx.groupby("inn").F.agg(matches="size", F_per_match="mean").round(2).to_string() + "\n```")
            if side == "bat":
                ph = x.groupby("phase").agg(balls=("y", "size"), pressure_balls=("pw", lambda v: (v >= PRESS).sum()),
                                            SR=("runs", lambda v: 100 * v.mean()), value_total=("y", "sum"))
                ph["share_of_value_%"] = 100 * ph.value_total / x.y.sum()
                say("By phase:\n```\n" + ph.drop(columns="value_total").round(1).to_string() + "\n```")
            tt = gx.groupby("team").F.agg(matches="size", F_per_match="mean")
            tt.index = [teams.get(t, t) for t in tt.index]
            tt["team_toughness_rank"] = team_str.toughness_rank.reindex(gx.groupby("team").size().index).to_numpy()
            say("By opponent team (most matches first):\n```\n" + tt.sort_values("matches", ascending=False).head(15).round(2).to_string() + "\n```\n")
    (out_dir("final") / "18_deep_dive.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
