"""External exception E2 (see ASSUMPTIONS_LOG P6): fetch the super-over deliveries that are
missing from the supplied ball_by_ball.csv, from the local Cricsheet copy, and convert them to
our column format. Every row is tagged source='external'.

Recoverable: 13613 (Australia v Sri Lanka, 2022-02-13) and 21176 (New Zealand v Sri Lanka, 2023-04-02).
Not recoverable: 28962 (India v Afghanistan, 2024-01-17): Cricsheet withholds Afghanistan matches.

Needs outputs/external/match_map.csv and player_map.csv (run x1_link_cricsheet.py first).
Writes outputs/external/super_overs_external.csv and x2_report.md.
Run: .venv/bin/python analysis/x2_super_overs_external.py
"""
from pathlib import Path

import duckdb
import pandas as pd

from common import load_all, out_dir

DB = Path.home() / "Downloads/RR-External/cricket-mcp/data/cricket.duckdb"
MATCHES = [13613, 21176]
KIND = {"caught": "Caught", "caught and bowled": "Caught", "bowled": "Bowled", "lbw": "LBW",
        "run out": "RunOut", "stumped": "Stump", "hit wicket": "Hit Wicket"}
L: list[str] = []


def say(s=""):
    s = str(s)
    print(s)
    L.append(s)


def main():
    d = load_all()
    m, b = d["matches"], d["balls"]
    ext = out_dir("external")
    mm = pd.read_csv(ext / "match_map.csv", dtype={"cs_match_id": str})
    pm = pd.read_csv(ext / "player_map.csv", dtype={"cs_id": str})
    cs2ours = pm.set_index("cs_id").player_id
    names = pm.set_index("player_id").name
    con = duckdb.connect(str(DB), read_only=True)

    say("# External super overs\n")
    rows = []
    for mid in MATCHES:
        if (b.match_id.eq(mid) & (b.innings > 2)).any():
            say(f"{mid}: supplied data already has super-over balls; skipped.")
            continue
        cs_id = mm.loc[mm.match_id == mid, "cs_match_id"].iat[0]
        mr = m[m.match_id == mid].iloc[0]
        team_id = {mr.home_team: mr.home_team_id, mr.away_team: mr.away_team_id}
        dv = con.execute("""select d.*, i.batting_team, i.bowling_team from deliveries d
                            join innings i using (match_id, innings_number)
                            where match_id = ? and i.is_super_over order by innings_number, over_number, ball_number""",
                         [cs_id]).df()
        dv["innings_ball_num"] = dv.groupby("innings_number").cumcount() + 1
        for r in dv.itertuples():
            et = ("wide" if r.extras_wides else "Overstep" if r.extras_noballs else
                  "byes" if r.extras_byes else "legbyes" if r.extras_legbyes else None)
            e1 = r.extras_wides or r.extras_noballs or r.extras_byes or r.extras_legbyes
            e2 = (r.extras_byes + r.extras_legbyes) if r.extras_noballs else 0
            boundary = r.runs_batter in (4, 6) and not r.runs_non_boundary
            rows.append({
                "match_id": mid, "innings": r.innings_number, "overid": 1, "over_ball_num": r.innings_ball_num,
                "innings_ball_num": r.innings_ball_num,
                "batting_team_id": team_id[r.batting_team], "bowling_team_id": team_id[r.bowling_team],
                "striker_id": cs2ours.get(r.batter_id), "striker_name": names.get(cs2ours.get(r.batter_id), r.batter),
                "non_striker_id": cs2ours.get(r.non_striker_id),
                "non_striker_name": names.get(cs2ours.get(r.non_striker_id), r.non_striker),
                "bowler_id": cs2ours.get(r.bowler_id), "bowler_name": names.get(cs2ours.get(r.bowler_id), r.bowler),
                "runs": r.runs_batter, "is_four": boundary and r.runs_batter == 4, "is_six": boundary and r.runs_batter == 6,
                "is_wicket": bool(r.is_wicket), "dismissal_type": KIND.get(r.wicket_kind) if r.is_wicket else None,
                "dismissed_player_id": cs2ours.get(r.wicket_player_out_id) if r.is_wicket else None,
                "extras_type": et, "extras1_runs": e1, "extras_2_runs": e2, "source": "external",
            })
    con.close()
    so = pd.DataFrame(rows)
    say(f"Rows built: {len(so)}. Players not mapped to our ids: "
        f"{int(so[['striker_id', 'non_striker_id', 'bowler_id']].isna().sum().sum())}")
    so["total"] = so.runs + so.extras1_runs + so.extras_2_runs
    summ = so.groupby(["match_id", "innings", "batting_team_id"]).agg(runs=("total", "sum"), wkts=("is_wicket", "sum"),
                                                                      deliveries=("total", "size")).reset_index()
    say("Super-over totals (check against matches.csv result):\n```\n" + summ.to_string(index=False) + "\n```")
    say("```\n" + m[m.match_id.isin(MATCHES)][["match_id", "home_team", "away_team", "result", "win_team_id"]]
        .to_string(index=False) + "\n```")
    say("Ball by ball:\n```\n" + so[["match_id", "innings", "innings_ball_num", "striker_name", "bowler_name", "runs",
                                     "extras_type", "extras1_runs", "dismissal_type"]].to_string(index=False) + "\n```")
    so.drop(columns="total").to_csv(ext / "super_overs_external.csv", index=False)
    (ext / "x2_report.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
