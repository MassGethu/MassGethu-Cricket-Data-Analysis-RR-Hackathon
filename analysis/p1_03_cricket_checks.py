"""Phase 1, step 3: cricket-specific data checks.

Covers: how runs/extras are split across columns, which deliveries are legal, how overid
and the ball-number columns count, super overs, rain-revised matches, no results/ties,
dismissal types (incl. retired hurt / retired out), impact-player flags, and odd values
(bowl_speed, timestamps, bowlers with >4 overs). Writes outputs/phase1/03_cricket_checks.md.

Run: .venv/bin/python analysis/p1_03_cricket_checks.py
"""
import pandas as pd

from common import load_all, out_dir

L: list[str] = []


def say(s=""):
    s = str(s)
    print(s)
    L.append(s)


def section(t):
    say(f"\n## {t}")


def main():
    d = load_all()
    b, m, pe = d["balls"], d["matches"], d["playing_eleven"]
    say("# Phase 1 — cricket-specific checks")

    section("1. Runs and extras columns")
    say("`runs` = runs off the bat; `extras1_runs` = the extra itself (wide/no-ball penalty + any runs "
        "taken on it, or byes/leg-byes); `extras_2_runs` = byes/leg-byes taken on a no-ball.")
    say("Evidence: on wides `runs` is always 0 and extras1_runs carries the runs; on byes/leg-byes `runs` is 0:")
    say("```\n" + pd.crosstab(b.extras_type.fillna("(none)"), b.runs).to_string() + "\n```")
    say("```\n" + pd.crosstab(b.extras_type.fillna("(none)"), b.extras1_runs).to_string() + "\n```")
    say("Overstep = no-ball. 'other' always has extras1_runs = 1 and keeps bat runs -> behaves like a no-ball "
        "(tested on over counts below).")
    odd = b[(b.extras_type.isna()) & (b.extras1_runs + b.extras_2_runs > 0)]
    say(f"Rows with extra runs but no extras_type: {len(odd)}")
    say(f"Non-boundary 4s (all-run): {((b.runs == 4) & ~b.is_four).sum()}, non-boundary 6s: {((b.runs == 6) & ~b.is_six).sum()}")

    section("2. Legal vs illegal balls, and how overs/ball numbers count")
    for label, illegal in [("wide + Overstep", ["wide", "Overstep"]),
                           ("wide + Overstep + other", ["wide", "Overstep", "other"])]:
        legal = ~b.extras_type.isin(illegal)
        per_over = b[legal].groupby(["match_id", "innings", "overid"]).size()
        say(f"Illegal = {label}: legal balls per over -> {per_over.value_counts().sort_index().to_dict()}")
    b["legal"] = ~b.extras_type.isin(["wide", "Overstep", "other"])
    say(f"overid range {b.overid.min()}–{b.overid.max()} (1-based: over 1 = first over). "
        f"over_ball_num range {b.over_ball_num.min()}–{b.over_ball_num.max()} (counts every delivery in the over, incl. extras).")
    seq = b.groupby(["match_id", "innings"]).innings_ball_num.agg(["min", "max", "count"])
    say(f"innings_ball_num starts at 1 in {(seq['min'] == 1).mean():.1%} of innings and is gap-free "
        f"(max == count) in {(seq['max'] == seq['count']).mean():.1%} -> it counts ALL deliveries, not legal balls.")
    obn = b.groupby(["match_id", "innings", "overid"]).over_ball_num.agg(["min", "max", "count"])
    say(f"over_ball_num gap-free within over in {(obn['max'] == obn['count']).mean():.2%} of overs.")
    legal_inn = b[b.legal].groupby(["match_id", "innings"]).size()
    say(f"Innings with >120 legal balls: {(legal_inn > 120).sum()}")
    # Overs with != 6 legal balls that are not the final over of an innings
    lpo = b[b.legal].groupby(["match_id", "innings", "overid"]).size().rename("n").reset_index()
    last = b.groupby(["match_id", "innings"]).overid.max().rename("last").reset_index()
    lpo = lpo.merge(last)
    bad = lpo[(lpo.n != 6) & (lpo.overid != lpo["last"])]
    say(f"Non-final overs without exactly 6 legal balls: {len(bad)}")
    if len(bad):
        say("```\n" + bad.head(15).to_string(index=False) + "\n```")

    section("3. Super overs (innings 3 and 4)")
    so = b[b.innings > 2]
    so_matches = so.match_id.unique()
    say(f"{len(so)} deliveries in innings 3/4 across {len(so_matches)} matches.")
    so_res = m[m.result.str.contains("super over|one over|eliminator", case=False)]
    say(f"Matches whose result mentions a super over: {len(so_res)}; of these, with innings 3/4 balls: "
        f"{so_res.match_id.isin(so_matches).sum()}")
    say("```\n" + so_res[["match_id", "match_date", "home_team", "away_team", "result"]].assign(
        has_so_balls=so_res.match_id.isin(so_matches)).to_string(index=False) + "\n```")

    section("4. Results: no results, abandoned, ties")
    res_kind = m.result.str.extract(r"(?i)(no result|abandoned|tie|super over|one over|won)")[0].str.lower()
    say(res_kind.value_counts(dropna=False).to_string())
    say(f"win_team_id missing: {m.win_team_id.isna().sum()}  -> by result: "
        f"{m[m.win_team_id.isna()].result.value_counts().to_dict()}")
    balls_per_match = b.groupby("match_id").size()
    nr = m[m.result.str.contains("No Result", case=False)]
    say(f"No Result matches with some balls bowled: {nr.match_id.isin(balls_per_match.index).sum()} of {len(nr)}")

    section("5. Rain-shortened / revised-target matches")
    rev = m[m[["first_inn_revised_overs", "second_inn_revised_overs", "revised_target"]].notna().any(axis=1)]
    leg = b[b.legal & (b.innings <= 2)].groupby(["match_id", "innings"]).size().unstack()
    rev = rev.merge(leg.rename(columns={1: "legal_balls_inn1", 2: "legal_balls_inn2"}),
                    left_on="match_id", right_index=True, how="left")
    say(f"{len(rev)} matches have revised overs/target. Revised-overs values look like BALLS, not overs "
        f"(e.g. 72 = 12 overs). Compare with legal balls actually bowled:")
    say("```\n" + rev[["match_id", "first_inn_revised_overs", "second_inn_revised_overs", "revised_target",
                       "legal_balls_inn1", "legal_balls_inn2", "result"]].to_string(index=False) + "\n```")
    # Shortened innings that have NO revision recorded (could be all-outs or targets reached; flag only large shortfalls in inn1 not all out)
    w1 = b[b.innings == 1].groupby("match_id").is_wicket.sum()
    leg1 = leg[1].dropna()
    short = leg1[(leg1 < 120) & (w1.reindex(leg1.index) < 10)]
    short = short[~short.index.isin(rev.match_id)]
    say(f"First innings < 120 legal balls, < 10 wickets, and NO revision recorded: {len(short)} matches "
        "(possible unrecorded rain cuts, or retired batters / data gaps):")
    say("```\n" + m[m.match_id.isin(short.index)][["match_id", "result"]].assign(
        legal_balls=short.reindex(m[m.match_id.isin(short.index)].match_id).values).to_string(index=False) + "\n```")

    section("6. Dismissals, incl. retired hurt / retired out")
    say("```\n" + b.dismissal_type.value_counts(dropna=False).to_string() + "\n```")
    rh = b[b.dismissed_player_id.notna() & ~b.is_wicket]
    say(f"Rows with dismissed_player_id but is_wicket = False and no dismissal_type: {len(rh)} "
        "-> interpreted as RETIRED HURT (not a wicket).")
    say("'Obstracting' vs 'Obstructing the field' are the same dismissal spelled two ways. 'Retire Out' "
        "(retired out, a tactical retirement) is counted as a wicket by the data.")
    nonstriker_out = b[b.is_wicket & (b.dismissed_player_id != b.striker_id)]
    say(f"Wickets where the dismissed player is not the striker (non-striker run outs etc.): {len(nonstriker_out)} "
        f"-> types {nonstriker_out.dismissal_type.value_counts().to_dict()}")
    say("Wickets by extras_type (bowler can't get credit for run outs/wides etc.): "
        f"{b[b.is_wicket].extras_type.fillna('(none)').value_counts().to_dict()}")

    section("7. Impact players (IPL 2023+)")
    imp = pe.merge(m[["match_id", "comp_id"]]).merge(d["competitions"][["comp_id", "comp_name"]])
    say("```\n" + imp.groupby("comp_name")[["is_impact", "is_impact_off"]].sum().query(
        "is_impact > 0 or is_impact_off > 0").to_string() + "\n```")
    per = pe.groupby(["match_id", "team_id"])[["is_impact", "is_impact_off"]].sum()
    say(f"Team-innings with impact sub in/out counts: {per[per.is_impact > 0].value_counts().to_dict()}")
    say(f"is_played=False rows (squad members who did not play): {(~pe.is_played).sum():,} — must be "
        "excluded when counting appearances.")

    section("8. Other oddities")
    say(f"bowl_speed: {(b.bowl_speed <= 0).sum():,} rows <= 0 (missing), {(b.bowl_speed > 170).sum()} rows > 170 km/h (impossible)")
    say(f"delivery_ist_time placeholder 'YYYY-MM-DD 00:00:00': {b.delivery_ist_time.str.contains('00:00:00 UTC').sum()} rows")
    say(f"stroke missing: {b.stroke.isna().sum():,} ({b.stroke.isna().mean():.1%})")
    bo = b[b.legal & (b.innings <= 2)].groupby(["match_id", "innings", "bowler_id"]).overid.nunique()
    say(f"Bowler spells with > 4 distinct overs in an innings: {(bo > 4).sum()}")
    consec = b[b.innings <= 2].drop_duplicates(["match_id", "innings", "overid"]).sort_values(
        ["match_id", "innings", "overid"])
    consec["prev"] = consec.groupby(["match_id", "innings"]).bowler_id.shift()
    say(f"Overs bowled by the same bowler as the previous over: {(consec.bowler_id == consec.prev).sum()} "
        "(illegal in cricket; may be a mid-over change being recorded under first bowler, or data error)")
    sb = b[b.striker_id == b.bowler_id]
    say(f"Rows where striker == bowler: {len(sb)}")
    say(f"Seasons (competitions.season) values: {sorted(d['competitions'].season.unique())} — split seasons like "
        "'2022/23' need mapping to a year.")

    (out_dir("phase1") / "03_cricket_checks.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
