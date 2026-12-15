"""Phase 2: the verified match-state table, one row per ball.

For every delivery it records the situation *before* the ball (score, wickets, balls left from the
revised schedule, target, runs needed, required and current run rate, game phase) and what happened
on the ball. Later phases (win probability, leverage, above-expected) read only this table.

Rules applied (see ASSUMPTIONS_LOG.md):
  D-rules   legal ball = not wide / no-ball; total = runs + extras1 + extras2; bowler runs exclude byes/leg-byes
  P2        super overs (innings 3+) kept and flagged; 6 balls, 2 wickets
  P3        no-result matches kept but flagged (baseline only)
  P4 / D8   rain games use the revised overs (stored in balls) and revised target
  P1 / P1b  A-team balls usable only for players with < 10 IPL + T20I matches in the data
  T3 / T4   phase from position in the *scheduled* innings, scaled for shortened games
  E2        external super-over rows included, tagged source='external'

Writes outputs/phase2/match_state.csv and 01_match_state.md.
Run: .venv/bin/python analysis/p2_01_match_state.py
"""
import numpy as np
import pandas as pd

from common import load_all, load_balls, out_dir

NO_BALLS = ["Overstep", "other"]
NOT_BOWLER_WKT = ["RunOut", "Retire Out", "Obstracting the field", "Obstructing the field"]
NEW_PLAYER_MAX_MATCHES = 10  # P1b
L: list[str] = []


def say(s=""):
    s = str(s)
    print(s)
    L.append(s)


def phase_bounds(sched_overs: int) -> tuple[int, int]:
    """(powerplay overs, death overs) for an innings of `sched_overs`. 20 overs -> (6, 5); scaled down
    in proportion for shortened games, at least 1 each (T4)."""
    return max(1, round(6 * sched_overs / 20)), max(1, round(5 * sched_overs / 20))


def build(d):
    m, c = d["matches"], d["competitions"].copy()
    supplied_type = pd.Series(np.where(c.comp_name.str.startswith("IPL"), "IPL",
                                       np.where(c.match_format == "T20I", "T20I", "A-team")), index=c.index)
    # External leagues (combined version, P6b) carry their own league code in `ctype`
    c["ctype"] = c["ctype"].fillna(supplied_type) if "ctype" in c.columns else supplied_type
    m = m.merge(c[["comp_id", "comp_name", "ctype"]], on="comp_id")
    keep = ["match_id", "comp_id", "comp_name", "ctype", "match_date", "stage", "knock_out", "win_team_id",
            "result", "revised_target", "first_inn_revised_overs", "second_inn_revised_overs"]
    b = load_balls(include_external=True).merge(m[keep], on="match_id", how="left")
    b = b.sort_values(["match_date", "match_id", "innings", "innings_ball_num"]).reset_index(drop=True)

    # --- what happened on the ball
    b["legal"] = ~b.extras_type.isin(["wide"] + NO_BALLS)
    b["faced"] = b.extras_type.ne("wide")
    b["total"] = b.runs + b.extras1_runs + b.extras_2_runs
    b["conceded"] = b.runs + b.extras1_runs.where(b.extras_type.isin(["wide"] + NO_BALLS), 0)
    b["dot"] = (b.legal & (b.total == 0)).astype(int)
    b["bowler_wkt"] = (b.is_wicket & ~b.dismissal_type.isin(NOT_BOWLER_WKT)).astype(int)

    # --- situation before the ball
    g = b.groupby(["match_id", "innings"])
    b["score_before"] = g.total.cumsum() - b.total
    b["wkts_before"] = g.is_wicket.cumsum() - b.is_wicket
    b["legal_before"] = g.legal.cumsum() - b.legal
    b["is_super_over"] = b.innings > 2
    sched = np.where(b.innings == 1, b.first_inn_revised_overs,
                     b.second_inn_revised_overs.fillna(b.first_inn_revised_overs))
    b["sched_balls"] = pd.Series(sched, index=b.index).fillna(120)        # D8: revised fields are in balls
    b.loc[b.is_super_over, "sched_balls"] = 6
    b["shortened"] = b.sched_balls < 120
    b.loc[b.is_super_over, "shortened"] = False
    b["balls_left"] = b.sched_balls - b.legal_before
    b["wkts_in_hand"] = np.where(b.is_super_over, 2, 10) - b.wkts_before

    tot = b.groupby(["match_id", "innings"]).total.sum()
    first = b.match_id.map(tot.xs(1, level="innings"))
    so1 = b.match_id.map(tot.xs(3, level="innings")) if (b.innings == 3).any() else np.nan
    b["target"] = np.select([b.innings == 2, b.innings == 4],
                            [b.revised_target.fillna(first + 1), so1 + 1], np.nan)
    b["chasing"] = b.innings.isin([2, 4])
    b["need"] = b.target - b.score_before
    b["rrr"] = np.where(b.chasing & (b.balls_left > 0), b.need * 6 / b.balls_left.clip(lower=1), np.nan)
    b["start_rrr"] = np.where(b.chasing, b.target * 6 / b.sched_balls, np.nan)  # asking rate at ball 1
    b["crr"] = np.where(b.legal_before > 0, b.score_before * 6 / b.legal_before.clip(lower=1), np.nan)

    # --- phase from position in the scheduled innings (T3/T4), using the over number within it
    sched_overs = np.ceil(b.sched_balls / 6).astype(int)
    pp, death = zip(*[phase_bounds(o) for o in sched_overs])
    b["pp_overs"], b["death_overs"] = pp, death
    b["phase"] = np.select([b.is_super_over, b.overid <= b.pp_overs, b.overid > sched_overs - b.death_overs],
                           ["super_over", "powerplay", "death"], "middle")

    # --- match flags
    b["no_result"] = b.result.str.contains("No Result|Abandoned", case=False, na=False)
    # Rain ended the chase early (not all out, overs not used up, target not reached) and the result
    # went to DLS. The state during play is still what the players faced at the time.
    i2 = b[b.innings == 2].groupby("match_id").agg(runs=("total", "sum"), wk=("is_wicket", "sum"),
                                                   legal=("legal", "sum"), sched=("sched_balls", "first"),
                                                   tgt=("target", "first"), res=("result", "first"))
    dls = i2.res.str.contains("D/L|DLS", case=False, na=False)
    stopped = dls & (i2.runs < i2.tgt) & (i2.wk < 10) & (i2.legal < i2.sched)
    # Target "reached" yet play went on: the stored revised target/overs are the end-of-match DLS par,
    # not the target the batters were chasing live (seen in 48610). State for that chase is unreliable.
    passed = b[(b.innings == 2) & (b.need <= 0)].match_id.unique()
    b["rain_stopped_chase"] = b.match_id.isin(i2.index[stopped | i2.index.isin(passed)])
    b["state_ok"] = ~((b.innings == 2) & b.match_id.isin(passed))

    # --- A-team rule (P1/P1b): count IPL + T20I matches each player played in the data
    pe = d["playing_eleven"]
    pe = pe[pe.is_played.astype(str).str.lower() == "true"].drop_duplicates(["match_id", "player_id"])
    main_mids = m.loc[m.ctype.isin(["IPL", "T20I"]), "match_id"]   # P1b counts IPL + T20I only
    n_main = pe[pe.match_id.isin(main_mids)].groupby("player_id").size()
    b["striker_main_matches"] = b.striker_id.map(n_main).fillna(0).astype(int)
    b["bowler_main_matches"] = b.bowler_id.map(n_main).fillna(0).astype(int)
    a = b.ctype == "A-team"
    b["use_bat"] = ~a | (b.striker_main_matches < NEW_PLAYER_MAX_MATCHES)
    b["use_bowl"] = ~a | (b.bowler_main_matches < NEW_PLAYER_MAX_MATCHES)
    return b, m


def checks(b, d):
    say("## Checks (each should be 0 or 'OK')\n")
    reg = b[~b.is_super_over]

    # 1 innings totals agree with Phase 1 reconciliation (supplied rows only)
    from p1_05_reconcile import innings_totals
    ref = innings_totals(d["balls"]).set_index(["match_id", "innings"])
    last = b[b.source == "supplied"].groupby(["match_id", "innings"]).agg(
        runs=("total", "sum"), wkts=("is_wicket", "sum"), legal_balls=("legal", "sum"))
    diff = (last[["runs", "wkts", "legal_balls"]] != ref[["runs", "wkts", "legal_balls"]]).any(axis=1).sum()
    say(f"1. Innings whose runs / wickets / legal balls differ from Phase 1 totals: {diff}")

    # 2 wickets never exceed the limit before a ball
    say(f"2. Balls bowled with all wickets already down: {int((b.wkts_in_hand <= 0).sum())}")

    # 3 no legal ball beyond the scheduled length
    over = b[b.legal & (b.balls_left <= 0)]
    say(f"3. Legal balls bowled after the scheduled balls ran out: {len(over)} "
        f"(in {over.groupby(['match_id', 'innings']).ngroups} innings)")
    if len(over):
        say("```\n" + over.groupby(["match_id", "innings", "ctype"]).agg(
            sched_balls=("sched_balls", "first"), extra_legal_balls=("legal", "sum")).reset_index()
            .to_string(index=False) + "\n```")

    # 4 no balls after the target was reached
    after = b[b.chasing & (b.need <= 0)]
    say(f"4. Balls bowled after the chasing side had already reached the target: {len(after)} "
        f"(all in innings flagged state_ok=False: {bool((~after.state_ok).all())})")
    if len(after):
        say("```\n" + after[["match_id", "innings", "overid", "score_before", "target", "result"]]
            .head(10).to_string(index=False) + "\n```")

    # 5 every chase ball has a target and a required rate
    ch = b[b.chasing]
    say(f"5. Chase balls missing target: {int(ch.target.isna().sum())}; missing required rate: "
        f"{int(ch.rrr.isna().sum())}")

    # 6 chase outcome matches the winner (excludes no-results and super-over-decided ties)
    fin = reg[reg.innings == 2].groupby("match_id").agg(score=("total", "sum"), target=("target", "first"),
                                                        bat=("batting_team_id", "first"),
                                                        win=("win_team_id", "first"), nr=("no_result", "first"))
    so_mids = set(b.loc[b.is_super_over, "match_id"])
    fin = fin[~fin.nr & ~fin.index.isin(so_mids) & fin.win.notna()]
    bad = fin[(fin.score >= fin.target) != (fin.bat == fin.win)]
    say(f"6. Completed chases where 'reached target' disagrees with the recorded winner: {len(bad)} "
        f"(of {len(fin)}); explained by rain stopping the chase (DLS): "
        f"{int(b[b.match_id.isin(bad.index)].groupby('match_id').rain_stopped_chase.first().sum())}")
    rs = b[b.rain_stopped_chase].drop_duplicates("match_id")
    say(f"   Rain-stopped chases flagged: {len(rs)} -> " + ", ".join(f"{r.match_id} ({r.result})" for r in rs.itertuples()))
    if len(bad):
        say("```\n" + bad.join(b.drop_duplicates("match_id").set_index("match_id").result)
            .to_string() + "\n```")


def summary(b):
    say("\n## What the table holds\n")
    say(f"Rows: {len(b):,} balls in {b.match_id.nunique():,} matches "
        f"({int((b.source == 'external').sum())} external rows: recovered super overs and, in the combined version, league balls).")
    t = b.groupby("ctype").agg(matches=("match_id", "nunique"), balls=("match_id", "size"),
                               usable_bat=("use_bat", "sum"), usable_bowl=("use_bowl", "sum"))
    say("```\n" + t.to_string() + "\n```")
    a = b[b.ctype == "A-team"]
    say(f"A-team rule (P1b, < {NEW_PLAYER_MAX_MATCHES} IPL+T20I matches): "
        f"{a[a.use_bat].striker_id.nunique()} of {a.striker_id.nunique()} batters and "
        f"{a[a.use_bowl].bowler_id.nunique()} of {a.bowler_id.nunique()} bowlers count as new.")
    say(f"No-result matches (baseline only, P3): {b[b.no_result].match_id.nunique()}; "
        f"shortened innings (rain, P4): {b[b.shortened].groupby(['match_id', 'innings']).ngroups} "
        f"in {b[b.shortened].match_id.nunique()} matches.")

    say("\n## Phase boundaries for shortened innings (T4)\n")
    sh = b[b.shortened].drop_duplicates(["match_id", "innings"])
    sh = sh.assign(sched_overs=np.ceil(sh.sched_balls / 6).astype(int))
    say("```\n" + sh.groupby("sched_overs")[["pp_overs", "death_overs"]].first()
        .assign(innings=sh.groupby("sched_overs").size()).to_string() + "\n```")
    say("Share of balls by phase:\n```\n" + (b.phase.value_counts(normalize=True) * 100).round(1)
        .to_string() + "\n```")

    say("\n## Example: last 8 balls of a shortened chase\n")
    mid = b[b.shortened & (b.innings == 2) & ~b.no_result].match_id.iloc[0]
    ex = b[(b.match_id == mid) & (b.innings == 2)].tail(8)
    say(f"Match {mid}: {ex.comp_name.iat[0]}, {ex.result.iat[0]}")
    say("```\n" + ex[["overid", "over_ball_num", "phase", "score_before", "wkts_before", "balls_left", "target",
                      "need", "rrr", "total", "is_wicket"]].round(2).to_string(index=False) + "\n```")


def main():
    d = load_all()
    b, _ = build(d)
    say("# Phase 2: match-state table\n")
    checks(b, d)
    summary(b)
    cols = ["match_id", "comp_id", "comp_name", "ctype", "match_date", "stage", "knock_out", "no_result",
            "rain_stopped_chase", "state_ok",
            "source", "innings", "is_super_over", "shortened", "overid", "over_ball_num", "innings_ball_num",
            "phase", "pp_overs", "death_overs", "batting_team_id", "bowling_team_id",
            "striker_id", "non_striker_id", "bowler_id", "striker_main_matches", "bowler_main_matches",
            "use_bat", "use_bowl",
            "score_before", "wkts_before", "wkts_in_hand", "legal_before", "sched_balls", "balls_left",
            "target", "need", "rrr", "start_rrr", "crr",
            "runs", "total", "conceded", "extras_type", "legal", "faced", "dot", "is_four", "is_six",
            "is_wicket", "bowler_wkt", "dismissal_type", "dismissed_player_id", "win_team_id", "result"]
    out = out_dir("phase2")
    b[cols].to_csv(out / "match_state.csv", index=False)
    (out / "01_match_state.md").write_text("\n".join(L))
    say(f"\nWrote {out / 'match_state.csv'} ({len(cols)} columns).")


if __name__ == "__main__":
    main()
