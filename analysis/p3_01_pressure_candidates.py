"""Phase 3 prep: test candidate pressure situations against the data.

For each candidate we ask three questions:
  1. Can we measure it from the supplied columns? (or only via a proxy, or not at all)
  2. How many balls and players does it cover? A situation with very few balls can't drive a ranking.
  3. Do outcomes change there, compared with what is EXPECTED for that point of the innings?
     Expected = average outcome for the same innings (1st/2nd) and the same over number,
     so death-over hitting isn't mistaken for "pressure".
     Over-number situations (19th over, 6th over) are compared with neighbouring overs instead.

A real pressure situation does not HAVE to change average outcomes. Some players rise and
others fall, which can cancel out. Stakes (how much the result swings) are tested later with
the win-probability model. Outcome change is supporting evidence, not the definition.

The match state built here (score, wickets, balls left, target) is a simple first version.
Phase 2 builds and verifies it properly.

Scope: IPL and T20I, innings 1–2. A-team events are excluded until P1b is decided.
Super overs are reported separately.
Writes outputs/pressure/01_candidates.md and 01_candidates.csv.

Run: .venv/bin/python analysis/p3_01_pressure_candidates.py
"""
import numpy as np
import pandas as pd

from common import OUT, load_all, load_balls, out_dir

NO_BALLS = ["Overstep", "other"]
NOT_BOWLER_WKT = ["RunOut", "Retire Out", "Obstracting the field", "Obstructing the field"]
L: list[str] = []


def say(s=""):
    s = str(s)
    print(s)
    L.append(s)


def build(d):
    m, c = d["matches"], d["competitions"].copy()
    c["ctype"] = np.where(c.comp_name.str.startswith("IPL"), "IPL",
                          np.where(c.match_format == "T20I", "T20I", "Other"))
    m = m.merge(c[["comp_id", "ctype"]], on="comp_id")
    b = load_balls(include_external=True).merge(m[["match_id", "ctype", "match_date", "knock_out", "revised_target",
                            "first_inn_revised_overs", "second_inn_revised_overs", "result"]], on="match_id")
    b = b[b.ctype != "Other"].sort_values(["match_date", "match_id", "innings", "innings_ball_num"]).reset_index(drop=True)

    # Per-ball outcomes
    b["legal"] = ~b.extras_type.isin(["wide"] + NO_BALLS)
    b["faced"] = b.extras_type.ne("wide")
    b["total"] = b.runs + b.extras1_runs + b.extras_2_runs
    b["conceded"] = b.runs + b.extras1_runs.where(b.extras_type.isin(["wide"] + NO_BALLS), 0)
    b["dot"] = (b.legal & (b.conceded == 0)).astype(int)
    b["boundary"] = (b.is_four | b.is_six).astype(int)
    b["bowler_wkt"] = (b.is_wicket & ~b.dismissal_type.isin(NOT_BOWLER_WKT)).astype(int)

    # Simple match state, before each ball
    g = b.groupby(["match_id", "innings"])
    b["score_before"] = g.total.cumsum() - b.total
    b["wkts_before"] = g.is_wicket.cumsum() - b.is_wicket
    b["legal_before"] = g.legal.cumsum() - b.legal
    sched = np.where(b.innings == 1, b.first_inn_revised_overs,
                     b.second_inn_revised_overs.fillna(b.first_inn_revised_overs))
    b["sched_balls"] = pd.Series(sched).fillna(120).values  # revised fields are in balls (D8)
    b.loc[b.innings > 2, "sched_balls"] = 6
    b["balls_left"] = b.sched_balls - b.legal_before
    inn1 = b[b.innings == 1].groupby("match_id").total.sum()
    b["target"] = np.where(b.innings == 2, b.revised_target.fillna(b.match_id.map(inn1) + 1), np.nan)
    b["need"] = b.target - b.score_before
    b["rrr"] = np.where(b.balls_left > 0, b.need * 6 / b.balls_left.clip(lower=1), np.nan)
    b["no_result"] = b.result.str.contains("No Result|Abandoned", case=False)
    return b, m


def add_sequential_flags(b):
    """One pass in time order: dot streaks, partnership scoring, boundaries earlier in the over."""
    n = len(b)
    dot_streak = np.zeros(n, int)       # striker's consecutive dot balls faced just before this ball
    partner_sr = np.full(n, np.nan)     # non-striker's strike rate in the current partnership
    partner_balls = np.zeros(n, int)
    bdry_first2 = np.zeros(n, bool)     # boundary off the bat on legal ball 1 or 2 of this over
    stock_hit = np.zeros(n, bool)       # bowler hit for a boundary on their stock ball earlier this over
    after_bdry = np.zeros(n, bool)      # previous delivery in this over went for a boundary
    stock = b.groupby("bowler_id").delivery_style.agg(lambda s: s.mode().iat[0] if s.notna().any() else None)
    key_prev = None
    for i, r in enumerate(b.itertuples(index=False)):
        inn = (r.match_id, r.innings)
        if inn != key_prev:
            streak, pship = {}, {}
            key_prev, over_key = inn, None
        if (r.match_id, r.innings, r.overid) != over_key:
            over_key, legal_in_over, hit_early, hit_stock, prev_bdry = (r.match_id, r.innings, r.overid), 0, False, False, False
        dot_streak[i] = streak.get(r.striker_id, 0)
        pr, pb = pship.get(r.non_striker_id, (0, 0))
        partner_balls[i] = pb
        partner_sr[i] = 100 * pr / pb if pb else np.nan
        bdry_first2[i], stock_hit[i], after_bdry[i] = hit_early, hit_stock, prev_bdry
        # update state with this ball
        if r.faced:
            streak[r.striker_id] = streak.get(r.striker_id, 0) + 1 if r.runs == 0 else 0
            sr, sb = pship.get(r.striker_id, (0, 0))
            pship[r.striker_id] = (sr + r.runs, sb + 1)
        if r.legal:
            legal_in_over += 1
        isb = bool(r.is_four or r.is_six)
        if isb and legal_in_over <= 2:
            hit_early = True
        if isb and r.delivery_style == stock.get(r.bowler_id):
            hit_stock = True
        prev_bdry = isb
        if r.is_wicket:  # new partnership: reset partnership tallies (dot streaks are per batter, kept)
            pship = {}
    b["dot_streak"], b["partner_sr"], b["partner_balls"] = dot_streak, partner_sr, partner_balls
    b["bdry_first2_before"], b["stock_hit_before"], b["after_bdry"] = bdry_first2, stock_hit, after_bdry
    return b


def add_form_flags(b, pe):
    """Previous-game flags, using each player's previous appearance in the data (any IPL/T20I)."""
    order = b.drop_duplicates("match_id")[["match_id", "match_date"]].sort_values(["match_date", "match_id"])
    order["seq"] = range(len(order))
    seq = order.set_index("match_id").seq
    # Batting innings scores
    bi = b[b.faced & (b.innings <= 2)].groupby(["striker_id", "match_id"]).runs.sum().rename("r").reset_index()
    bi["seq"] = bi.match_id.map(seq)
    bi = bi.sort_values(["striker_id", "seq"])
    gb = bi.groupby("striker_id").r
    bi["prev_50"] = gb.shift(1) >= 50
    bi["last3_low"] = (gb.shift(1) < 15) & (gb.shift(2) < 15) & (gb.shift(3) < 15)
    bi["first_inn"] = bi.groupby("striker_id").cumcount() == 0
    # Bowling match figures
    bo = b[b.innings <= 2].groupby(["bowler_id", "match_id"]).agg(
        w=("bowler_wkt", "sum"), r=("conceded", "sum"), lb=("legal", "sum")).reset_index()
    bo["seq"] = bo.match_id.map(seq)
    bo = bo.sort_values(["bowler_id", "seq"])
    gw, gr, gl = (bo.groupby("bowler_id")[x] for x in ["w", "r", "lb"])
    bo["prev_3w"] = gw.shift(1) >= 3
    w3 = gw.shift(1) + gw.shift(2) + gw.shift(3)
    e3 = 6 * (gr.shift(1) + gr.shift(2) + gr.shift(3)) / (gl.shift(1) + gl.shift(2) + gl.shift(3))
    bo["last3_poor"] = (w3 <= 1) & (e3 > 9)
    bo["first_match"] = bo.groupby("bowler_id").cumcount() == 0
    # "Debut proxy": the first match in the data, only when that is after 2022 (so the player
    # wasn't already playing before the data starts). It still can't see pre-2022 careers in other formats.
    first_day = pd.concat([b.groupby("striker_id").match_date.min(), b.groupby("bowler_id").match_date.min()]
                          ).groupby(level=0).min()
    late = set(first_day[first_day >= "2023-01-01"].index)
    b = b.merge(bi[["striker_id", "match_id", "prev_50", "last3_low", "first_inn"]], on=["striker_id", "match_id"], how="left")
    b = b.merge(bo[["bowler_id", "match_id", "prev_3w", "last3_poor", "first_match"]], on=["bowler_id", "match_id"], how="left")
    b["debut_bat"] = b.first_inn.fillna(False).astype(bool) & b.striker_id.isin(late)
    b["debut_bowl"] = b.first_match.fillna(False).astype(bool) & b.bowler_id.isin(late)
    # TRUE debuts (exception E1): T20I or IPL debut match, from Cricsheet career dates (x1_link_cricsheet.py).
    # Players Cricsheet can't link (mostly Afghanistan-only) are left unflagged.
    deb = pd.read_csv(OUT / "external" / "debuts.csv")
    pairs = set()
    for col in ["T20I_debut_match_id", "IPL_debut_match_id"]:
        x = deb.dropna(subset=[col])
        pairs |= set(zip(x.player_id.astype(int), x[col].astype(int)))
    b["true_debut_bat"] = [(s, mi) in pairs for s, mi in zip(b.striker_id, b.match_id)]
    b["true_debut_bowl"] = [(s, mi) in pairs for s, mi in zip(b.bowler_id, b.match_id)]
    # Captaincy
    cap = pe[pe.is_captain.astype(str) == "True"][["match_id", "player_id"]].drop_duplicates()
    capset = set(map(tuple, cap.values))
    b["bat_captain"] = [(mi, s) in capset for mi, s in zip(b.match_id, b.striker_id)]
    b["bowl_captain"] = [(mi, s) in capset for mi, s in zip(b.match_id, b.bowler_id)]
    for col in ["prev_50", "last3_low", "prev_3w", "last3_poor"]:
        b[col] = b[col].fillna(False).astype(bool)
    return b


OUTCOMES = {"runs_per_ball_x100": "runs", "conceded_per_ball_x100": "conceded", "dot_pct": "dot",
            "boundary_pct": "boundary", "bowler_wkt_pct": "bowler_wkt"}


def compare(b, mask, label, persp, measurable, base):
    """Actual vs expected (same innings + over cell) for the flagged balls."""
    f = b[mask & base]
    row = {"situation": label, "perspective": persp, "measurable": measurable, "balls": len(f),
           "players": f["striker_id" if persp == "bat" else "bowler_id"].nunique(),
           "players_20plus_balls": (f.groupby("striker_id" if persp == "bat" else "bowler_id").size() >= 20).sum()}
    for name, col in OUTCOMES.items():
        a, e = f[col].mean(), f[f"exp_{col}"].mean()
        row[name] = f"{100 * a:.1f} vs {100 * e:.1f}"
        row[f"d_{col}"] = round(100 * (a - e), 1)
    # Within-player change: each player's (actual - expected) in the situation minus their own
    # (actual - expected) on all other balls, averaged over players weighted by situation balls.
    # This removes "who" (good players appear more in some situations) and keeps "when".
    pid = "striker_id" if persp == "bat" else "bowler_id"
    pool = b[base & (b.faced if persp == "bat" else True)]
    main_col = "runs" if persp == "bat" else "conceded"
    for col, nm in [(main_col, "within_runs_x100"), ("dot", "within_dot_pct"), ("bowler_wkt", "within_wkt_pct")]:
        resid = pool[col] - pool[f"exp_{col}"]
        flag = mask.reindex(pool.index).fillna(False).astype(bool)
        g = pd.DataFrame({"pid": pool[pid], "flag": flag, "r": resid}).groupby(["pid", "flag"]).r.agg(["mean", "size"]).unstack()
        g = g.dropna()
        g = g[(g[("size", True)] >= 1) & (g[("size", False)] >= 30)]  # need a normal to compare with
        w = g[("size", True)]
        row[nm] = round(100 * ((g[("mean", True)] - g[("mean", False)]) * w).sum() / w.sum(), 1) if len(g) else np.nan
    return row


def main():
    d = load_all()
    pe = d["playing_eleven"].drop_duplicates(["match_id", "team_id", "player_id"])
    b, m = build(d)
    b = add_sequential_flags(b)
    b = add_form_flags(b, pe)
    reg = (b.innings <= 2) & ~b.no_result
    # Expected = mean outcome in the same (innings, over) cell, from all regular balls
    cell = b[reg].groupby(["innings", "overid"])[list(OUTCOMES.values())].mean().add_prefix("exp_")
    b = b.join(cell, on=["innings", "overid"])

    death = b.overid >= 16
    close19 = reg & (b.overid == 19) & (b.innings == 2) & (b.need > 0) & (b.need <= 2.5 * b.balls_left) & (b.wkts_before <= 8)
    close_finish = (b.innings == 2) & (b.balls_left <= 30) & (b.need > 0) & \
                   (b.need >= 0.8 * b.balls_left) & (b.need <= 2.0 * b.balls_left) & (b.wkts_before <= 8)
    collapse = b.groupby(["match_id", "innings"]).is_wicket.transform(
        lambda s: s.rolling(18, min_periods=1).sum().shift(1).fillna(0)) >= 2
    balls_into_inns = b[b.faced].groupby(["match_id", "innings", "striker_id"]).cumcount()
    b["striker_ball_no"] = balls_into_inns.reindex(b.index)
    # N9 (analyst idea): dots piling up in the powerplay put the batting side under pressure.
    # Powerplay length scales for shortened games (T4); dots counted for the batting side so far.
    pp_overs = np.maximum(1, np.round(6 * np.ceil(b.sched_balls / 6) / 20))
    in_pp = (b.overid <= pp_overs) & (b.innings <= 2)
    b["pp_dots_before"] = (b["dot"].where(in_pp, 0).groupby([b.match_id, b.innings]).cumsum() - b["dot"].where(in_pp, 0))
    start_rrr = b.target * 6 / b.sched_balls
    pp6, pp10, pp_low = in_pp & (b.pp_dots_before >= 6), in_pp & (b.pp_dots_before >= 10), in_pp & (b.pp_dots_before <= 2)
    cand = [
        # (label, mask, perspective, measurable, source)
        ("C1 Debut (first match in data, after 2022) [bat]", b.debut_bat, "bat", "proxy", "cricketers"),
        ("C1 Debut (first match in data, after 2022) [bowl]", b.debut_bowl, "bowl", "proxy", "cricketers"),
        ("C1 TRUE debut, T20I or IPL (Cricsheet dates) [bat]", b.true_debut_bat & b.faced, "bat", "yes (external dates)", "cricketers"),
        ("C1 TRUE debut, T20I or IPL (Cricsheet dates) [bowl]", b.true_debut_bowl, "bowl", "yes (external dates)", "cricketers"),
        ("C3 Rest of over after boundary on ball 1–2 [bowl]", b.bdry_first2_before, "bowl", "yes", "cricketers"),
        ("C5 After being hit on stock delivery this over [bowl]", b.stock_hit_before, "bowl", "proxy", "cricketers"),
        ("C6 Dot streak >=3 while partner SR >=150 [bat]", (b.dot_streak >= 3) & (b.partner_sr >= 150) & (b.partner_balls >= 6) & b.faced, "bat", "yes", "cricketers"),
        ("C7 Scored 50+ last innings [bat]", b.prev_50 & b.faced, "bat", "yes", "cricketers"),
        ("C7 Took 3+ wkts last match [bowl]", b.prev_3w, "bowl", "yes", "cricketers"),
        ("C8 Last 3 innings all <15 (spot at risk) [bat]", b.last3_low & b.faced, "bat", "proxy", "cricketers"),
        ("C8 Last 3 matches <=1 wkt & econ>9 (spot at risk) [bowl]", b.last3_poor, "bowl", "proxy", "cricketers"),
        ("C10 Knockout match [bat]", (b.knock_out == 1) & b.faced, "bat", "yes", "cricketers"),
        ("C10 Knockout match [bowl]", b.knock_out == 1, "bowl", "yes", "cricketers"),
        ("N1 Chase: required rate >=10, >=6 balls left [bat]", (b.innings == 2) & (b.rrr >= 10) & (b.balls_left >= 6) & b.faced, "bat", "yes", "research"),
        ("N1 Chase: required rate >=10, >=6 balls left [bowl]", (b.innings == 2) & (b.rrr >= 10) & (b.balls_left >= 6), "bowl", "yes", "research"),
        ("N2 Close finish: last 30 balls, need 0.8–2 runs/ball [bat]", close_finish & b.faced, "bat", "yes", "research"),
        ("N2 Close finish: last 30 balls, need 0.8–2 runs/ball [bowl]", close_finish, "bowl", "yes", "research"),
        ("N3 New batter (first 5 balls) after 2+ wkts in last 3 overs [bat]", (b.striker_ball_no < 5) & collapse & b.faced, "bat", "yes", "research"),
        ("N3-control New batter (first 5 balls), NO collapse [bat]", (b.striker_ball_no < 5) & ~collapse & b.faced, "bat", "yes", "control"),
        ("N4 Batter on 3+ consecutive dots [bat]", (b.dot_streak >= 3) & b.faced, "bat", "yes", "research"),
        ("N5 Ball after conceding a boundary [bowl]", b.after_bdry, "bowl", "yes", "research"),
        ("N6 Captain batting [bat]", b.bat_captain & b.faced, "bat", "yes", "research"),
        ("N6 Captain bowling [bowl]", b.bowl_captain, "bowl", "yes", "research"),
        # Over-number pressure for bowlers (C2/C4, analyst-flagged as a main pressure moment).
        # Expected already adjusts for the over, so these rows ask: does a bowler do worse than
        # *their own* normal in these overs, beyond what everyone does in that over?
        ("C4 Powerplay overs 1–6 [bowl]", b.overid <= 6, "bowl", "yes", "cricketers"),
        ("C4 Last powerplay over (6th) [bowl]", b.overid == 6, "bowl", "yes", "cricketers"),
        ("C2 Death overs 16–20 [bowl]", death, "bowl", "yes", "cricketers"),
        ("C2 19th over [bowl]", b.overid == 19, "bowl", "yes", "cricketers"),
        ("C2 Last over (20th) [bowl]", b.overid == 20, "bowl", "yes", "cricketers"),
        ("C2 Close 19th over of a live chase [bowl]", close19, "bowl", "yes", "cricketers"),
        ("C2 Death overs 16–20 [bat]", death & b.faced, "bat", "yes", "cricketers"),
        # Required run rate bands (chases only), to see if pressure grows with the asking rate.
        ("N7 Chase RRR 8–10 [bat]", (b.innings == 2) & b.rrr.between(8, 10, inclusive="left") & (b.balls_left >= 6) & b.faced, "bat", "yes", "research"),
        ("N7 Chase RRR 12+ [bat]", (b.innings == 2) & (b.rrr >= 12) & (b.balls_left >= 6) & b.faced, "bat", "yes", "research"),
        ("N7 Chase RRR 12+ [bowl]", (b.innings == 2) & (b.rrr >= 12) & (b.balls_left >= 6), "bowl", "yes", "research"),
        ("N8 RRR risen 2+ above the starting rate [bat]", (b.innings == 2) & (b.rrr >= b.target * 6 / b.sched_balls + 2) & (b.balls_left >= 6) & b.faced, "bat", "yes", "research (Bhattacharjee-Lemmer idea)"),
        ("N9 Powerplay, batting side 6+ dots so far, any innings [bat]", pp6 & b.faced, "bat", "yes", "analyst"),
        ("N9 Powerplay, 6+ dots, batting first [bat]", pp6 & (b.innings == 1) & b.faced, "bat", "yes", "analyst"),
        ("N9 Powerplay, 6+ dots, chase start RRR >= 10 (big) [bat]", pp6 & (b.innings == 2) & (start_rrr >= 10) & b.faced, "bat", "yes", "analyst"),
        ("N9 Powerplay, 6+ dots, chase start RRR 7-10 (normal) [bat]", pp6 & (b.innings == 2) & start_rrr.between(7, 10, inclusive="left") & b.faced, "bat", "yes", "analyst"),
        ("N9 Powerplay, 6+ dots, chase start RRR < 7 (low-scoring) [bat]", pp6 & (b.innings == 2) & (start_rrr < 7) & b.faced, "bat", "yes", "analyst"),
        ("N9 Powerplay, batting side 10+ dots so far [bat]", pp10 & b.faced, "bat", "yes", "analyst"),
        ("N9-control Powerplay, 0-2 dots so far [bat]", pp_low & b.faced, "bat", "yes", "control"),
        ("N9 Powerplay, batting side 6+ dots so far [bowl]", pp6, "bowl", "yes", "analyst"),
        ("N8 RRR risen 2+ above the starting rate [bowl]", (b.innings == 2) & (b.rrr >= b.target * 6 / b.sched_balls + 2) & (b.balls_left >= 6), "bowl", "yes", "research (Bhattacharjee-Lemmer idea)"),
    ]
    rows = [compare(b, mk, lab, p, meas, reg) | {"source": src} for lab, mk, p, meas, src in cand]
    # N9 fair test: compare each batter only with their OWN other powerplay balls, so "start of innings"
    # effects cancel out and only the dot build-up is left.
    pp_base = reg & in_pp
    for lab, mk in [("N9-PP-only 6+ dots, any innings [bat]", pp6),
                    ("N9-PP-only 6+ dots, batting first [bat]", pp6 & (b.innings == 1)),
                    ("N9-PP-only 6+ dots, chase start RRR >= 10 (big) [bat]", pp6 & (b.innings == 2) & (start_rrr >= 10)),
                    ("N9-PP-only 6+ dots, chase start RRR 7-10 (normal) [bat]", pp6 & (b.innings == 2) & start_rrr.between(7, 10, inclusive="left")),
                    ("N9-PP-only 6+ dots, chase start RRR < 7 (low-scoring) [bat]", pp6 & (b.innings == 2) & (start_rrr < 7)),
                    ("N9-PP-only 10+ dots, any innings [bat]", pp10)]:
        rows.append(compare(b, mk & b.faced, lab, "bat", "yes", pp_base) | {"source": "analyst (vs own powerplay)"})

    # Debut split (analyst: a debutant who starts well gets "in the zone" and stops feeling the pressure).
    # Each row compares debut balls with the same player's NON-debut balls in the same state, so the
    # normal getting-set effect cancels out and only the debut part is left.
    fb = b[b.faced].groupby(["match_id", "innings", "striker_id"]).runs
    b["striker_runs_before"] = (fb.cumsum() - b.loc[b.faced, "runs"]).reindex(b.index)
    sr = 100 * b.striker_runs_before / b.striker_ball_no.where(b.striker_ball_no > 0)
    gb = b.groupby(["match_id", "bowler_id"])
    b["bowler_legal_before"] = gb.legal.cumsum() - b.legal
    b["bowler_conceded_before"] = gb.conceded.cumsum() - b.conceded
    econ = 6 * b.bowler_conceded_before / b.bowler_legal_before.where(b.bowler_legal_before > 0)
    sb, bl = b.striker_ball_no, b.bowler_legal_before
    debut_bat, debut_bowl = b.true_debut_bat & b.faced, b.true_debut_bowl
    splits = [
        ("D1 Debut bat: first 10 balls faced", debut_bat, sb < 10, "bat"),
        ("D2 Debut bat: ball 11+", debut_bat, sb >= 10, "bat"),
        ("D3 Debut bat: ball 11+, started well (SR so far >= 130)", debut_bat, (sb >= 10) & (sr >= 130), "bat"),
        ("D4 Debut bat: ball 11+, struggling (SR so far < 100)", debut_bat, (sb >= 10) & (sr < 100), "bat"),
        ("D5 Debut bowl: first over (first 6 legal balls)", debut_bowl, bl < 6, "bowl"),
        ("D6 Debut bowl: after first over", debut_bowl, bl >= 6, "bowl"),
        ("D7 Debut bowl: after first over, good start (econ so far <= 7)", debut_bowl, (bl >= 6) & (econ <= 7), "bowl"),
        ("D8 Debut bowl: after first over, hit early (econ so far > 9)", debut_bowl, (bl >= 6) & (econ > 9), "bowl"),
    ]
    # Analyst idea: a debut bowler smashed in their first 2–3 balls feels pressure on the next 2–3.
    # "Smashed" = a boundary or 8+ runs conceded in the bowler's first 3 legal balls of the match.
    # Pressure balls = their legal balls 4–6. Compared with the same bowler's usual balls 4–6 of a match.
    first3 = b.groupby(["match_id", "bowler_id"]).apply(
        lambda g: pd.Series({"bdry3": ((g.legal.cumsum() <= 3) & g.legal & g.boundary.astype(bool)).any(),
                             "runs3": g.conceded[g.legal.cumsum().shift(fill_value=0) < 3].sum()}),
        include_groups=False)
    smashed = first3.bdry3 | (first3.runs3 >= 8)
    b["smashed_early"] = pd.MultiIndex.from_arrays([b.match_id, b.bowler_id]).map(smashed).fillna(False).astype(bool)
    next3 = bl.between(3, 5)
    splits += [
        ("D9 Debut bowl: balls 4–6 after being smashed in first 3", debut_bowl & b.smashed_early, next3, "bowl"),
        ("D9-control Non-debut bowl: balls 4–6 after being smashed in first 3", ~b.true_debut_bowl & b.smashed_early, next3, "bowl"),
        ("D9-control Debut bowl: balls 4–6, NOT smashed", debut_bowl & ~b.smashed_early, next3, "bowl"),
    ]
    for lab, mk, state, persp in splits:
        rows.append(compare(b, mk & state, lab + f" [{persp}]", persp, "yes (external dates)", reg & state)
                    | {"source": "analyst (vs own non-debut balls in same state)"})
    res = pd.DataFrame(rows)

    say("# Candidate pressure situations: do outcomes change?\n")
    say("Scope: IPL + T20I, innings 1–2, no-result matches excluded. Each cell shows "
        "**actual vs expected** (expected = average for the same innings and over number). "
        "Batting rows use runs per ball; bowling rows use runs conceded per ball.\n")
    show = res.copy()
    show["runs/ball x100"] = np.where(show.perspective == "bat", show.runs_per_ball_x100, show.conceded_per_ball_x100)
    say("```\n" + show[["situation", "measurable", "balls", "players_20plus_balls", "runs/ball x100", "dot_pct",
              "boundary_pct", "bowler_wkt_pct"]].to_string(index=False) + "\n```")
    say("\nWithin-player change (the player in this situation vs the same player on other balls, both "
        "relative to expected). Positive runs = scores/concedes more than their own normal.\n")
    say("```\n" + res[["situation", "within_runs_x100", "within_dot_pct", "within_wkt_pct"]].to_string(index=False) + "\n```")

    say("\n## Over-number situations (C2 19th over, C4 powerplay / 6th over): raw rates by over")
    tab = b[reg].groupby(["innings", "overid"]).agg(
        balls=("legal", "size"), conceded_x100=("conceded", "mean"), dot_pct=("dot", "mean"),
        boundary_pct=("boundary", "mean"), wkt_pct=("bowler_wkt", "mean"))
    tab[["conceded_x100", "dot_pct", "boundary_pct", "wkt_pct"]] *= 100
    say("```\n" + tab.loc[(slice(None), [4, 5, 6, 7, 17, 18, 19, 20]), :].round(1).to_string() + "\n```")
    say(f"\n19th over of a chase that is still alive (need <= 2.5 runs/ball): {close19.sum():,} balls, "
        f"conceded/ball x100 {100 * b[close19].conceded.mean():.1f}, wkt% {100 * b[close19].bowler_wkt.mean():.1f}, "
        f"dot% {100 * b.loc[close19, "dot"].mean():.1f}")

    so = b[b.innings > 2]
    say(f"\n## Super overs (P2: maximum pressure): {len(so)} balls, {so.match_id.nunique()} matches, "
        f"{so.striker_id.nunique()} batters, {so.bowler_id.nunique()} bowlers. Runs/ball x100 "
        f"{100 * so.total.mean():.0f}, wicket% {100 * so.is_wicket.mean():.1f}. Too few balls to drive a "
        "ranking alone. They will enter as the top-pressure balls in the rating.")

    say("\n## Not measurable from this data")
    say("- C9 'Bowling without clarity / too many opinions': no column records team talk or instructions. "
        "This is a psychological factor, so it can only be a limitation in the report.")
    say("- C1 debuts: the 'first match in data' row is the old proxy. The TRUE debut rows use Cricsheet career dates "
        "(exception E1); players Cricsheet can't link (mostly Afghanistan-only) are left unflagged.")

    out = out_dir("pressure")
    res.to_csv(out / "01_candidates.csv", index=False)
    (out / "01_candidates.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
