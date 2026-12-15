"""External leagues (decision P6b, Unstop round page allows combining public data): convert men's club T20
league matches from the local Cricsheet copy (read-only) into our CSV format, then check the conversion.

Scope: 2022 onwards, 6-ball overs, leagues below. Excluded: IPL (already supplied), The Hundred (5-ball
overs), Major Clubs T20, European T20 PL, CSA Pro20, women's competitions.
IDs: our player_id where the player is linked (player_map.csv, x1); otherwise a stable synthetic id
= -int(cricsheet_id, 16) (negative, so it can never clash with ours). Team, competition and match ids
are synthetic and stable (derived from names / Cricsheet match ids). Every row has source='external'.

Writes outputs/external/leagues/{competitions,matches,balls,players}.csv and x3_report.md.
Needs outputs/external/player_map.csv (run x1_link_cricsheet.py first).
Run: .venv/bin/python analysis/x3_external_leagues.py
"""
from pathlib import Path
import zlib

import duckdb
import numpy as np
import pandas as pd

from common import out_dir

DB = Path.home() / "Downloads/RR-External/cricket-mcp/data/cricket.duckdb"
LEAGUES = {
    "Caribbean Premier League": "CPL", "Pakistan Super League": "PSL", "Bangladesh Premier League": "BPL",
    "International League T20": "ILT20", "Big Bash League": "BBL", "SA20": "SA20", "Major League Cricket": "MLC",
    "Lanka Premier League": "LPL", "Vitality Blast": "Blast", "Vitality Blast Men": "Blast", "Super Smash": "SuperSmash",
    "Syed Mushtaq Ali Trophy": "SMAT", "CSA T20 Challenge": "CSAT20", "Nepal Premier League": "NPL",
    "Cricket Ireland Inter-Provincial Twenty20 Trophy": "IrelandIP",
}
# Playoff / knockout stages (flag for P11 knockout boost). Group stage and 5th-place play-off are not knockouts.
KNOCKOUT_STAGES = {"Final", "Eliminator", "Quarter Final", "Semi Final", "Semi-Final", "Qualifier 1", "Qualifier 2",
                   "Qualifier", "Challenger", "Knockout", "Preliminary Quarter Final", "Play-off", "3rd Place Play-Off"}
KIND = {"caught": "Caught", "caught and bowled": "Caught", "bowled": "Bowled", "lbw": "LBW", "run out": "RunOut",
        "stumped": "Stump", "hit wicket": "Hit Wicket", "retired out": "Retire Out",
        "obstructing the field": "Obstructing the field", "handled the ball": "Handled the ball",
        "hit the ball twice": "Hit the ball twice", "timed out": "Timed out"}
NOT_A_WICKET = {"retired hurt", "retired not out"}   # same as the supplied data (D-rule: retired hurt is not a wicket)
L: list[str] = []


def say(s=""):
    s = str(s)
    print(s)
    L.append(s)


def sid(text: str, base: int) -> int:
    """Stable synthetic id from a name."""
    return base + zlib.crc32(text.encode()) % 10_000_000


def overs_to_balls(o):
    if pd.isna(o):
        return np.nan
    o = float(o)
    return int(o) * 6 + round((o - int(o)) * 10)


def fetch(con):
    names = list(LEAGUES)
    m = con.execute(f"""select * from matches where match_type='T20' and gender='male' and team_type='club'
                        and date_start >= '2022-01-01' and coalesce(balls_per_over, 6) = 6
                        and event_name in ({','.join('?' * len(names))})""", names).df()
    ids = m.match_id.tolist()
    con.register("ids", pd.DataFrame({"match_id": ids}))
    inn = con.execute("select i.* from innings i join ids using (match_id)").df()
    dv = con.execute("""select d.* from deliveries d join ids using (match_id)
                        order by match_id, innings_number, over_number, ball_number""").df()
    pl = con.execute("select player_id, player_name from players").df()
    return m, inn, dv, pl


def build(m, inn, dv, pl, pm):
    m = m.copy()
    m["league"] = m.event_name.map(LEAGUES)
    m["comp_name"] = m.league + " " + m.season.astype(str)
    comps = m.drop_duplicates("comp_name")[["comp_name", "league", "season"]].copy()
    comps["comp_id"] = [sid(c, 900_000_000) for c in comps.comp_name]
    comps["match_format"] = "T20"
    comps["ctype"] = comps.league
    m = m.merge(comps[["comp_name", "comp_id"]], on="comp_name")

    team_id = lambda t: sid(t, 800_000_000)
    m["match_id_ours"] = 100_000_000 + m.match_id.astype(int)
    mid = dict(zip(m.match_id, m.match_id_ours))

    # --- deliveries -> our columns
    d = dv.copy()
    d = d.merge(inn[["match_id", "innings_number", "batting_team", "bowling_team"]], on=["match_id", "innings_number"])
    d["match_id_ours"] = d.match_id.map(mid)
    cs2ours = pm.dropna(subset=["cs_id"]).set_index("cs_id").player_id
    to_id = lambda s: s.map(cs2ours).astype("float").fillna(s.map(lambda x: -int(x, 16) if isinstance(x, str) else np.nan))
    nm = pl.set_index("player_id").player_name
    et = np.select([d.extras_wides > 0, d.extras_noballs > 0, d.extras_byes > 0, d.extras_legbyes > 0],
                   ["wide", "Overstep", "byes", "legbyes"], None)
    e1 = np.select([d.extras_wides > 0, d.extras_noballs > 0, d.extras_byes > 0, d.extras_legbyes > 0],
                   [d.extras_wides, d.extras_noballs, d.extras_byes, d.extras_legbyes], 0)
    # byes/leg-byes off a no-ball, plus any penalty runs, go in the second extras column
    e2 = np.where(d.extras_noballs > 0, d.extras_byes + d.extras_legbyes, 0) + d.extras_penalty.fillna(0)
    real_wkt = d.is_wicket.fillna(False) & ~d.wicket_kind.isin(NOT_A_WICKET)
    boundary = d.runs_batter.isin([4, 6]) & ~d.runs_non_boundary.fillna(False)
    b = pd.DataFrame({
        "match_id": d.match_id_ours, "innings": d.innings_number, "overid": d.over_number + 1,
        "over_ball_num": d.groupby(["match_id", "innings_number", "over_number"]).cumcount() + 1,
        "innings_ball_num": d.groupby(["match_id", "innings_number"]).cumcount() + 1,
        "batting_team_id": d.batting_team.map(team_id), "bowling_team_id": d.bowling_team.map(team_id),
        "striker_id": to_id(d.batter_id), "striker_name": d.batter,
        "non_striker_id": to_id(d.non_striker_id), "non_striker_name": d.non_striker,
        "bowler_id": to_id(d.bowler_id), "bowler_name": d.bowler,
        "runs": d.runs_batter, "is_four": boundary & (d.runs_batter == 4), "is_six": boundary & (d.runs_batter == 6),
        "is_wicket": real_wkt, "dismissal_type": np.where(real_wkt, d.wicket_kind.map(KIND), None),
        "dismissed_player_id": np.where(real_wkt, to_id(d.wicket_player_out_id), np.nan),
        "extras_type": et, "extras1_runs": e1, "extras_2_runs": e2, "source": "external",
        "cs_runs_total": d.runs_total,
    })

    # --- matches -> our columns (rain revisions, knockouts, result text)
    i2 = inn[(inn.innings_number == 2)].set_index("match_id")
    tot = b.assign(t=b.runs + b.extras1_runs + b.extras_2_runs).groupby(["match_id", "innings"]).agg(
        runs=("t", "sum"), legal=("extras_type", lambda x: (~x.isin(["wide", "Overstep"])).sum()),
        wk=("is_wicket", "sum"))
    rows = []
    for r in m.itertuples():
        ours = r.match_id_ours
        ops_balls = int(r.overs_per_side or 20) * 6
        t_runs = i2.target_runs.get(r.match_id, np.nan)
        t_balls = overs_to_balls(i2.target_overs.get(r.match_id, np.nan))
        f = tot.loc[(ours, 1)] if (ours, 1) in tot.index else None
        first_rev = ops_balls if ops_balls < 120 else np.nan
        # first innings cut short by rain, and the chase was set on the same reduced overs
        if f is not None and f.wk < 10 and not pd.isna(t_balls) and f.legal == t_balls and t_balls < ops_balls:
            first_rev = t_balls
        normal_target = (f.runs + 1) if f is not None else np.nan
        revised = (not pd.isna(t_runs)) and ((t_runs != normal_target) or (not pd.isna(t_balls) and t_balls < 120))
        teams = [r.team1, r.team2]
        method = r.outcome_method if isinstance(r.outcome_method, str) else ""
        if r.outcome_result == "no result":
            res, win = "No Result", np.nan
        elif r.outcome_result == "tie":
            res, win = f"Match Tied{' (' + method + ')' if method else ''}", np.nan
        elif isinstance(r.outcome_winner, str):
            how = (f"{int(r.outcome_by_runs)} runs" if not pd.isna(r.outcome_by_runs) else
                   f"{int(r.outcome_by_wickets)} wickets" if not pd.isna(r.outcome_by_wickets) else "")
            res = f"{r.outcome_winner} Won by {how}" + (f" ({method} method, DLS-type)" if method else "")
            win = team_id(r.outcome_winner)
        else:
            res, win = "No Result", np.nan
        rows.append({
            "match_id": ours, "comp_id": r.comp_id, "match_number": r.event_match_number, "match_date": str(r.date_start)[:10],
            "stage": r.event_stage if isinstance(r.event_stage, str) else "League",
            "home_team_id": team_id(teams[0]), "home_team": teams[0], "away_team_id": team_id(teams[1]), "away_team": teams[1],
            "first_inn_revised_overs": first_rev,
            "second_inn_revised_overs": t_balls if revised and not pd.isna(t_balls) and t_balls < 120 else (
                first_rev if not pd.isna(first_rev) else np.nan),
            "revised_target": t_runs if revised else np.nan,
            "knock_out": int(r.event_stage in KNOCKOUT_STAGES) if isinstance(r.event_stage, str) else 0,
            "win_team_id": win, "result": res, "league": r.league, "cs_match_id": r.match_id,
            "cs_method": method, "cs_by_runs": float(r.outcome_by_runs) if not pd.isna(r.outcome_by_runs) else np.nan, "cs_by_wickets": float(r.outcome_by_wickets) if not pd.isna(r.outcome_by_wickets) else np.nan,
        })
    mt = pd.DataFrame(rows)
    players = pd.concat([b[["striker_id", "striker_name"]].set_axis(["player_id", "name"], axis=1),
                         b[["bowler_id", "bowler_name"]].set_axis(["player_id", "name"], axis=1),
                         b[["non_striker_id", "non_striker_name"]].set_axis(["player_id", "name"], axis=1)]
                        ).dropna().drop_duplicates("player_id")
    players["ours"] = players.player_id > 0
    return comps, mt, b, players, inn


def checks(comps, mt, b, players, inn, dv):
    say("## Conversion checks\n")
    b = b.assign(total=b.runs + b.extras1_runs + b.extras_2_runs,
                 legal=~b.extras_type.isin(["wide", "Overstep"]))
    # 1 innings totals match Cricsheet's own runs_total
    g = b.groupby(["match_id", "innings"]).agg(ours=("total", "sum"), cs=("cs_runs_total", "sum"))
    bad = g[g.ours != g.cs]
    say(f"1. Innings whose converted total differs from Cricsheet runs_total: {len(bad)} of {len(g)}")
    if len(bad):
        say("```\n" + bad.head(10).to_string() + "\n```")
    # 2 results reproduce (plain results only)
    reg = b[b.innings <= 2]
    t = reg.groupby(["match_id", "innings"]).agg(runs=("total", "sum"), wk=("is_wicket", "sum"),
                                                 bat=("batting_team_id", "first")).unstack()
    t.columns = [f"{a}{b}" for a, b in t.columns]
    mm = mt.set_index("match_id").join(t)
    plain = mm[mm.win_team_id.notna() & (mm.cs_method == "")]
    first_won = plain.win_team_id == plain["bat1"]
    by_runs_ok = (plain["runs1"] - plain["runs2"] == plain.cs_by_runs.astype(float))
    by_wk_ok = (10 - plain["wk2"] == plain.cs_by_wickets.astype(float)) & (plain["runs2"] > plain["runs1"])
    ok = np.where(first_won, by_runs_ok, by_wk_ok)
    say(f"2. Plain results (no rain method) whose margin reproduces from the balls: {int(ok.sum())} of {len(plain)}")
    if (~ok).sum():
        bad = plain[~ok]
        say("```\n" + pd.DataFrame({"result": bad.result, "inn1": bad["runs1"], "inn2": bad["runs2"],
                                    "wk2": bad["wk2"]}).head(10).to_string() + "\n```")
    # 3 rain games
    rev = mt[mt.revised_target.notna() | mt.first_inn_revised_overs.notna()]
    say(f"3. Rain-affected matches with revised overs/target: {len(rev)} "
        f"(rain-rule results: {int((mt.cs_method != '').sum())}; methods {mt.cs_method[mt.cs_method != ''].value_counts().to_dict()})")
    # 4 schedule and target sanity (same rules as Phase 2 checks)
    sched = np.where(reg.innings == 1, reg.match_id.map(mt.set_index("match_id").first_inn_revised_overs),
                     reg.match_id.map(mt.set_index("match_id").second_inn_revised_overs))
    sched = pd.Series(sched, index=reg.index).fillna(120)
    legal_before = reg.groupby(["match_id", "innings"]).legal.cumsum() - reg.legal
    past = reg[reg.legal & (legal_before >= sched)]
    say(f"4. Legal balls bowled past the scheduled length: {len(past)} in {past.match_id.nunique()} matches")
    if len(past):
        x = past.groupby(["match_id", "innings"]).size().rename("extra_balls").reset_index().merge(
            mt[["match_id", "league", "result", "first_inn_revised_overs", "second_inn_revised_overs"]], on="match_id")
        say("```\n" + x.head(12).to_string(index=False) + "\n```")
    i2 = reg[reg.innings == 2]
    tgt = i2.match_id.map(mt.set_index("match_id").revised_target).fillna(
        i2.match_id.map(t["runs1"]) + 1)
    score_before = i2.groupby("match_id").total.cumsum() - i2.total
    after = i2[score_before >= tgt]
    say(f"5. Balls bowled after the chase target was already reached: {len(after)} in {after.match_id.nunique()} matches")
    if len(after):
        say("```\n" + mt[mt.match_id.isin(after.match_id.unique())][["match_id", "league", "result", "revised_target",
                                                                      "second_inn_revised_overs"]].head(10).to_string(index=False) + "\n```")
    # 6 ordering: duplicate (over, ball) numbers in Cricsheet
    dup = dv.duplicated(["match_id", "innings_number", "over_number", "ball_number"]).sum()
    say(f"6. Duplicate (innings, over, ball) numbers in Cricsheet rows: {dup} (order kept as Cricsheet sorts them)")
    # coverage
    say("\n## What was added\n")
    lg = b.merge(mt[["match_id", "league"]], on="match_id")
    cov = lg.groupby("league").agg(matches=("match_id", "nunique"), balls=("match_id", "size"),
                                   balls_faced_by_our_players=("striker_id", lambda x: int((x > 0).sum())),
                                   balls_bowled_by_our_players=("bowler_id", lambda x: int((x > 0).sum())))
    say("```\n" + cov.sort_values("balls", ascending=False).to_string() + "\n```")
    say(f"Total: {mt.match_id.nunique():,} matches, {len(b):,} balls. Players: {len(players):,} "
        f"({int(players.ours.sum())} are our players, the rest get synthetic ids). "
        f"Knockout matches: {int(mt.knock_out.sum())}. No-results: {int((mt.result == 'No Result').sum())}. "
        f"Ties: {int(mt.result.str.startswith('Match Tied').sum())}. Super-over innings: {int((b.innings > 2).groupby(b.match_id).any().sum())} matches.")


def main():
    pm = pd.read_csv(out_dir("external") / "player_map.csv", dtype={"cs_id": str})
    con = duckdb.connect(str(DB), read_only=True)
    m, inn, dv, pl = fetch(con)
    con.close()
    say("# External leagues: conversion\n")
    comps, mt, b, players, inn = build(m, inn, dv, pl, pm)
    checks(comps, mt, b, players, inn, dv)
    out = out_dir("external/leagues")
    comps.to_csv(out / "competitions.csv", index=False)
    mt.to_csv(out / "matches.csv", index=False)
    b.drop(columns="cs_runs_total").to_csv(out / "balls.csv", index=False)
    players.to_csv(out / "players.csv", index=False)
    (out / "x3_report.md").write_text("\n".join(L))
    say(f"\nWrote {out}/ (competitions, matches, balls, players).")


if __name__ == "__main__":
    main()
