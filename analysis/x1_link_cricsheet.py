"""External exception E1 (see ASSUMPTIONS_LOG P6): link our matches and players to Cricsheet
and get each player's TRUE T20I and IPL debut dates.

Cricsheet is read from the local cricket-mcp database (read-only; nothing is sent anywhere,
and the external repo is not modified).

How linking works (no guessing from names):
  1. Match link: for each of our matches, find Cricsheet men's T20 matches within ±1 day
     whose 1st-innings runs and delivery count are identical to ours.
  2. Player link: inside each linked match, line up deliveries in the same innings, over and
     position in the over (only overs where both sides have the same number of deliveries).
     Each of our striker/bowler ids "votes" for the Cricsheet id on the same delivery.
     The winning id must hold at least 80% of that player's votes.
  3. Debuts: a player's first Cricsheet appearance (batting, non-striking or bowling) in a men's
     T20 international, and in the IPL. Limitation: if a player neither batted nor bowled on
     debut, Cricsheet's first appearance is later, so we also use our own playing_eleven
     (see the debut flag rule in ASSUMPTIONS_LOG).

Outputs (outputs/external/, git-ignored): match_map.csv, player_map.csv, debuts.csv, x1_report.md
Run: .venv/bin/python analysis/x1_link_cricsheet.py
"""
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from common import load_all, out_dir

DB = Path.home() / "Downloads/RR-External/cricket-mcp/data/cricket.duckdb"
L: list[str] = []


def say(s=""):
    s = str(s)
    print(s)
    L.append(s)


def cricsheet():
    con = duckdb.connect(str(DB), read_only=True)
    cm = con.sql("""select match_id as cs_match_id, date_start, team1, team2, team_type, event_name
                    from matches where gender='male' and match_type in ('T20','IT20')
                    and date_start between '2021-12-25' and '2026-12-31'""").df()
    cd = con.sql("""select d.match_id as cs_match_id, d.innings_number, d.over_number, d.ball_number,
                           d.batter, d.batter_id, d.bowler, d.bowler_id, d.non_striker_id, d.runs_total
                    from deliveries d join matches m using (match_id)
                    where m.gender='male' and m.match_type in ('T20','IT20')
                    and m.date_start between '2021-12-25' and '2026-12-31'""").df()
    # Career appearances for debut dates: every men's T20 since records began
    app = con.sql("""
        with a as (
          select match_id, batter_id as pid from deliveries union
          select match_id, non_striker_id from deliveries union
          select match_id, bowler_id from deliveries)
        select a.pid as cs_id, m.match_id as cs_match_id, m.date_start, m.team_type, m.event_name
        from a join matches m using (match_id)
        where m.gender='male' and m.match_type in ('T20','IT20') and a.pid is not null""").df()
    names = con.sql("select player_id as cs_id, player_name as cs_name, country from players").df()
    con.close()
    return cm, cd, app, names


def main():
    d = load_all()
    b, m = d["balls"], d["matches"]
    cm, cd, app, csnames = cricsheet()

    # ---- 1. match link -------------------------------------------------------------
    ours1 = b[b.innings == 1].groupby("match_id").agg(r1=("runs", "size"))
    ours1["t1"] = b[b.innings == 1].assign(t=b.runs + b.extras1_runs + b.extras_2_runs).groupby("match_id").t.sum()
    ours1 = ours1.rename(columns={"r1": "n1"}).join(m.set_index("match_id")[["match_date"]])
    cs1 = cd[cd.innings_number == 1].groupby("cs_match_id").agg(n1=("runs_total", "size"), t1=("runs_total", "sum"))
    cs1 = cs1.join(cm.set_index("cs_match_id")[["date_start", "team1", "team2", "event_name"]])
    cand = ours1.reset_index().merge(cs1.reset_index(), on=["n1", "t1"])
    dd = (pd.to_datetime(cand.match_date) - pd.to_datetime(cand.date_start)).dt.days.abs()
    cand = cand[dd <= 1]
    multi = cand.groupby("match_id").size()
    keep = ["match_id", "cs_match_id", "match_date", "date_start", "team1", "team2", "event_name"]
    mm = cand[cand.match_id.isin(multi[multi == 1].index)][keep].assign(how="runs+deliveries")
    # Fallback for the rest (ambiguous, or innings-1 totals differ because of scorer errors):
    # same date (±1 day) and the same pair of team names.
    norm = lambda s: s.str.lower().str.replace(r"[^a-z]", "", regex=True)
    rest = m[m.match_id.isin(ours1.index.difference(mm.match_id))].copy()
    rest["pair"] = [frozenset(x) for x in zip(norm(rest.home_team), norm(rest.away_team))]
    cmx = cm.assign(pair=[frozenset(x) for x in zip(norm(cm.team1), norm(cm.team2))])
    fb = rest.merge(cmx, on="pair")
    fb = fb[(pd.to_datetime(fb.match_date) - pd.to_datetime(fb.date_start)).dt.days.abs() <= 1]
    fbn = fb.groupby("match_id").size()
    fb = fb[fb.match_id.isin(fbn[fbn == 1].index)][keep].assign(how="date+teams")
    mm = pd.concat([mm, fb], ignore_index=True)
    say("# Cricsheet link report\n")
    say(f"Our matches with balls: {len(ours1)}. Linked: {len(mm)} "
        f"({(mm.how == 'runs+deliveries').sum()} by identical 1st-innings runs + deliveries, "
        f"{(mm.how == 'date+teams').sum()} by date + team names). Not linked: {len(ours1) - len(mm)}.")
    nf = m[m.match_id.isin(ours1.index.difference(mm.match_id))]
    say("Not found, by competition:\n```\n" + nf.merge(d["competitions"][["comp_id", "comp_name"]]).comp_name
        .value_counts().to_string() + "\n```")

    # ---- 2. player link via delivery alignment ------------------------------------------
    ob = b.merge(mm[["match_id", "cs_match_id"]], on="match_id").sort_values(["match_id", "innings", "innings_ball_num"])
    ob["pos"] = ob.groupby(["match_id", "innings", "overid"]).cumcount()
    ob["over0"] = ob.overid - 1
    cb = cd[cd.cs_match_id.isin(mm.cs_match_id)].sort_values(["cs_match_id", "innings_number", "over_number", "ball_number"])
    cb["pos"] = cb.groupby(["cs_match_id", "innings_number", "over_number"]).cumcount()
    on = ob.groupby(["match_id", "innings", "overid"]).size().rename("n_ours").reset_index()
    cn = cb.groupby(["cs_match_id", "innings_number", "over_number"]).size().rename("n_cs").reset_index()
    al = ob.merge(on, on=["match_id", "innings", "overid"]).merge(
        cb.merge(cn, on=["cs_match_id", "innings_number", "over_number"]),
        left_on=["cs_match_id", "innings", "over0", "pos"], right_on=["cs_match_id", "innings_number", "over_number", "pos"])
    al = al[al.n_ours == al.n_cs]
    say(f"Deliveries aligned (same over length in both sources): {len(al):,} of {len(ob):,} ({len(al) / len(ob):.1%}).")
    votes = pd.concat([al[["striker_id", "batter_id"]].set_axis(["player_id", "cs_id"], axis=1),
                       al[["non_striker_id_x", "non_striker_id_y"]].set_axis(["player_id", "cs_id"], axis=1),
                       al[["bowler_id_x", "bowler_id_y"]].set_axis(["player_id", "cs_id"], axis=1)])
    vc = votes.value_counts().rename("votes").reset_index()
    tot = vc.groupby("player_id").votes.transform("sum")
    vc["share"] = vc.votes / tot
    best = vc.sort_values("votes", ascending=False).drop_duplicates("player_id")
    pmap = best[best.share >= 0.8].copy()
    weak = best[best.share < 0.8]
    dup_cs = pmap[pmap.duplicated("cs_id", keep=False)]
    all_players = pd.Index(pd.concat([b.striker_id, b.non_striker_id, b.bowler_id]).unique())
    say(f"Players in our ball data: {len(all_players)}. Linked with >=80% agreement: {len(pmap)}. "
        f"Weak (<80%): {len(weak)}. Never aligned: {len(all_players.difference(best.player_id))}. "
        f"Cricsheet ids claimed by 2+ of our ids: {dup_cs.cs_id.nunique()}.")
    names = pd.concat([b[["striker_id", "striker_name"]].set_axis(["player_id", "name"], axis=1),
                       b[["bowler_id", "bowler_name"]].set_axis(["player_id", "name"], axis=1),
                       b[["non_striker_id", "non_striker_name"]].set_axis(["player_id", "name"], axis=1)]
                      ).drop_duplicates("player_id")
    pmap = pmap.merge(names, on="player_id").merge(csnames, on="cs_id", how="left")
    say("Spot check (random 12 links):\n```\n" + pmap.sample(12, random_state=1)[["name", "cs_name", "votes", "share"]]
        .to_string(index=False) + "\n```")
    if len(weak):
        say("Weak links (not used):\n```\n" + weak.merge(names, on="player_id").merge(csnames, on="cs_id", how="left")
            [["name", "cs_name", "votes", "share"]].head(20).to_string(index=False) + "\n```")

    # ---- 3. debuts ----------------------------------------------------------------------
    app = app[app.cs_id.isin(pmap.cs_id)]
    t20i = app[app.team_type == "international"].groupby("cs_id").date_start.min().rename("t20i_debut_cs")
    ipl = app[app.event_name == "Indian Premier League"].groupby("cs_id").date_start.min().rename("ipl_debut_cs")
    first = app.groupby("cs_id").date_start.min().rename("first_t20_cs")
    deb = pmap[["player_id", "name", "cs_id", "cs_name", "country"]].join(t20i, on="cs_id").join(ipl, on="cs_id").join(first, on="cs_id")
    # Debut-match flag: our first is_played match in that competition type, provided Cricsheet's
    # first appearance is not earlier (else the player had already debuted).
    c = d["competitions"].copy()
    c["ctype"] = np.where(c.comp_name.str.startswith("IPL"), "IPL", np.where(c.match_format == "T20I", "T20I", "Other"))
    pe = d["playing_eleven"].drop_duplicates(["match_id", "team_id", "player_id"])
    pe = pe[pe.is_played].merge(m[["match_id", "comp_id", "match_date"]]).merge(c[["comp_id", "ctype"]])
    firsts = pe.sort_values(["match_date", "match_id"]).drop_duplicates(["player_id", "ctype"])
    for ct, col in [("T20I", "t20i_debut_cs"), ("IPL", "ipl_debut_cs")]:
        f = firsts[firsts.ctype == ct].set_index("player_id")[["match_id", "match_date"]]
        deb = deb.join(f.rename(columns={"match_id": f"first_{ct}_match", "match_date": f"first_{ct}_date"}), on="player_id")
        cs_date = pd.to_datetime(deb[col])
        our_date = pd.to_datetime(deb[f"first_{ct}_date"])
        deb[f"{ct}_debut_match_id"] = deb[f"first_{ct}_match"].where(cs_date.isna() | (cs_date >= our_date - pd.Timedelta(days=1)))
    n_t = deb.T20I_debut_match_id.notna().sum()
    n_i = deb.IPL_debut_match_id.notna().sum()
    say(f"\nDebut matches found inside our data: T20I {n_t}, IPL {n_i}. "
        f"Players whose first T20I in our data is NOT their debut (already capped): "
        f"{(deb.first_T20I_match.notna() & deb.T20I_debut_match_id.isna()).sum()}.")
    say("Examples:\n```\n" + deb[deb.IPL_debut_match_id.notna()][["name", "ipl_debut_cs", "first_IPL_date", "t20i_debut_cs"]]
        .head(8).to_string(index=False) + "\n```")

    # Who could not be linked, and does it matter? (balls faced + bowled in IPL/T20I)
    unl = all_players.difference(pmap.player_id)
    vol = (b[b.striker_id.isin(unl)].groupby("striker_id").size().rename("faced").to_frame()
           .join(b[b.bowler_id.isin(unl)].groupby("bowler_id").size().rename("bowled"), how="outer").fillna(0))
    vol = vol.join(names.set_index("player_id")).sort_values("faced", ascending=False)
    vol["total"] = vol.faced + vol.bowled
    say(f"\nUnlinked players: {len(unl)} — with 250+ balls faced or bowled: {(vol[['faced', 'bowled']].max(axis=1) >= 250).sum()}"
        " (these will have NO true debut date; for them the debut flag stays unknown, not 'not debut').")
    say("```\n" + vol[vol[["faced", "bowled"]].max(axis=1) >= 250][["name", "faced", "bowled"]].astype(
        {"faced": int, "bowled": int}).to_string() + "\n```")
    say("\nSanity check, known debuts (T20I / IPL):")
    say("```\n" + deb[deb.name.isin(["Yashasvi Jaiswal", "Rinku Singh", "Abhishek Sharma", "Namboori Tilak Varma",
                                      "Mayank Yadav", "Harshit Rana"])][["name", "t20i_debut_cs", "ipl_debut_cs",
                                                                         "T20I_debut_match_id"]].to_string(index=False) + "\n```")

    out = out_dir("external")
    mm.to_csv(out / "match_map.csv", index=False)
    pmap.to_csv(out / "player_map.csv", index=False)
    deb.to_csv(out / "debuts.csv", index=False)
    (out / "x1_report.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
