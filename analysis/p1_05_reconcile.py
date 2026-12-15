"""Phase 1, step 6: prove we read ball-by-ball correctly by rebuilding results.

Rules being tested:
  total runs on a ball = runs (bat) + extras1_runs + extras_2_runs
  wicket = is_wicket (retired hurt rows have is_wicket False, so they don't count)
  legal ball = not wide / Overstep / other

(1) Detailed scorecard for one match (default: 40725, DC v RR, 2025-04-16, tie + super over).
(2) Bulk check: for every decided match, parse 'Won by N runs/wickets' from matches.result and
    compare with the margin computed from the balls (non-DLS only; DLS margins depend on the
    revised target, checked separately against revised_target).
Writes outputs/phase1/05_reconcile.md and outputs/phase1/reconcile_mismatches.csv.

Run: .venv/bin/python analysis/p1_05_reconcile.py [match_id]
"""
import sys

import pandas as pd

from common import load_all, out_dir

L: list[str] = []


def say(s=""):
    s = str(s)
    print(s)
    L.append(s)


def innings_totals(b: pd.DataFrame) -> pd.DataFrame:
    b = b.assign(total=b.runs + b.extras1_runs + b.extras_2_runs,
                 legal=~b.extras_type.isin(["wide", "Overstep", "other"]))
    g = b.groupby(["match_id", "innings"])
    return pd.DataFrame({
        "batting_team_id": g.batting_team_id.first(),
        "runs": g.total.sum(),
        "wkts": g.is_wicket.sum(),
        "legal_balls": g.legal.sum(),
    }).reset_index()


def overs(n):
    return f"{n // 6}.{n % 6}"


def main():
    mid = int(sys.argv[1]) if len(sys.argv) > 1 else 40725
    d = load_all()
    b, m = d["balls"], d["matches"]
    tot = innings_totals(b)
    teams = pd.concat([m[["home_team_id", "home_team"]].set_axis(["id", "name"], axis=1),
                       m[["away_team_id", "away_team"]].set_axis(["id", "name"], axis=1)]).drop_duplicates("id")
    tname = teams.set_index("id")["name"]

    say(f"# Phase 1 — reconciliation\n\n## (1) Match {mid}")
    mr = m[m.match_id == mid].iloc[0]
    say(f"{mr.match_date}: {mr.home_team} v {mr.away_team} — matches.csv result: **{mr.result}** "
        f"(win_team_id {mr.win_team_id})")
    t = tot[tot.match_id == mid].copy()
    t["team"] = t.batting_team_id.map(tname)
    t["overs"] = t.legal_balls.map(overs)
    say("```\n" + t[["innings", "team", "runs", "wkts", "overs"]].to_string(index=False) + "\n```")
    bm = b[(b.match_id == mid) & (b.innings <= 2)].assign(
        legal=lambda x: ~x.extras_type.isin(["wide", "Overstep", "other"]))
    for inn, g in bm.groupby("innings"):
        bat = g[g.extras_type.ne("wide")].groupby("striker_name", sort=False).agg(
            R=("runs", "sum"), B=("runs", "size"), _4s=("is_four", "sum"), _6s=("is_six", "sum"))
        say(f"Innings {inn} batting (B = balls faced incl. no-balls, excl. wides):\n```\n{bat.to_string()}\n```")
        # Bowler is charged bat runs + wide/no-ball extras; byes/leg-byes (incl. extras_2_runs) are not.
        g = g.assign(conceded=g.runs + g.extras1_runs.where(g.extras_type.isin(["wide", "Overstep", "other"]), 0))
        bowl = g.groupby("bowler_name", sort=False).agg(
            balls=("legal", "sum"), R=("conceded", "sum"),
            W=("is_wicket", lambda s: (s & ~g.loc[s.index, "dismissal_type"].isin(
                ["RunOut", "Retire Out", "Obstracting the field", "Obstructing the field"])).sum()))
        bowl["O"] = bowl.balls.map(overs)
        say(f"Innings {inn} bowling (R excludes byes/leg-byes; W excludes run outs):\n```\n"
            f"{bowl[['O', 'R', 'W']].to_string()}\n```")

    say("\n## (2) Bulk check of every decided match")
    m2 = m.copy()
    ex = m2.result.str.extract(r"(?i)won\s+by\s+(\d+)\s+(run|wicket)")
    m2["margin"] = pd.to_numeric(ex[0])
    m2["kind"] = ex[1].str.lower()
    m2["dls"] = m2.result.str.contains(r"D/?LS?|DLS", case=True, regex=True)
    i1 = tot[tot.innings == 1].set_index("match_id")
    i2 = tot[tot.innings == 2].set_index("match_id")
    m2 = m2.join(i1[["batting_team_id", "runs", "wkts"]].add_suffix("_1"), on="match_id").join(
        i2[["batting_team_id", "runs", "wkts"]].add_suffix("_2"), on="match_id")
    m2["calc_winner"] = pd.NA
    m2.loc[m2.runs_1 > m2.runs_2, "calc_winner"] = m2.batting_team_id_1
    m2.loc[m2.runs_2 > m2.runs_1, "calc_winner"] = m2.batting_team_id_2
    m2["calc_runs_margin"] = m2.runs_1 - m2.runs_2
    m2["calc_wkts_margin"] = 10 - m2.wkts_2
    dec = m2[m2.kind.notna()]
    plain = dec[~dec.dls & dec.revised_target.isna()]
    ok_win = (plain.calc_winner == plain.win_team_id)
    ok_margin = ((plain.kind == "run") & (plain.margin == plain.calc_runs_margin)) | (
        (plain.kind == "wicket") & (plain.margin == plain.calc_wkts_margin))
    say(f"Matches with 'Won by N runs/wickets' and no DLS/revision: {len(plain)}")
    say(f"  winner matches win_team_id: {ok_win.sum()} / {len(plain)}")
    say(f"  margin matches exactly:     {ok_margin.sum()} / {len(plain)}")
    bad = plain[~(ok_win & ok_margin)]
    cols = ["match_id", "result", "runs_1", "wkts_1", "runs_2", "wkts_2", "calc_runs_margin", "calc_wkts_margin"]
    if len(bad):
        say("Mismatches:\n```\n" + bad[cols].to_string(index=False) + "\n```")
    # DLS / revised: winner by runs should mean inn2 < target-1 ; by wickets inn2 >= target
    rv = dec[dec.revised_target.notna()].copy()
    # Rain can also END a chase early: then the chasing side can win 'by N runs' if ahead of the
    # DLS par score (par = revised_target - 1), so margin = runs_2 - par.
    par = rv.revised_target - 1
    rv["chase_ok"] = ((rv.kind == "wicket") & (rv.runs_2 >= rv.revised_target)) | (
        (rv.kind == "run") & (rv.win_team_id == rv.batting_team_id_1) & (par - rv.runs_2 == rv.margin)) | (
        (rv.kind == "run") & (rv.win_team_id == rv.batting_team_id_2) & (rv.runs_2 - par == rv.margin))
    say(f"Revised-target matches: {len(rv)}; consistent with revised_target: {rv.chase_ok.sum()}")
    if (~rv.chase_ok).any():
        say("```\n" + rv[~rv.chase_ok][["match_id", "result", "revised_target", "runs_1", "runs_2", "wkts_2"]
                         ].to_string(index=False) + "\n```")
    dls_norev = dec[dec.dls & dec.revised_target.isna()]
    say(f"DLS results with NO revised_target recorded: {len(dls_norev)} -> "
        f"{dls_norev.match_id.tolist()}")
    out = out_dir("phase1")
    bad[cols].to_csv(out / "reconcile_mismatches.csv", index=False)
    (out / "05_reconcile.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
