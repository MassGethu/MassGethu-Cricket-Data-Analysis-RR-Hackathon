"""Phase 3b: the final pressure weight for every ball, for batters and for bowlers.

Starts from the leverage index (LI, Phase 3) and applies the analyst's decisions, in this order:
  1. Base = LI (P10: raw leverage). Super overs already sit at the 99th-percentile LI (P2, T8).
  2. Boosts x1.5, only where LI > 1 (quiet balls stay quiet), not stacked (T10):
       knockout balls, both sides (P11 b2); a debut batter's first 10 balls faced, batting side (P11 d2).
  3. Floors (minimum weight), applied after boosts:
       powerplay dots (P12 b), batting side: once the batting side has 6+ dots in the powerplay, the rest of
         the powerplay gets >= 1.5 in a big chase (start RRR >= 10), >= 1.0 otherwise, none in a
         low-scoring chase (start RRR < 7);
       debut bowler smashed early (P13 e1), bowling side: boundary or 8+ runs in their first 3 legal balls
         -> their next 3 legal balls get >= 1.5.
  4. No weight (left out of pressure, kept for baselines): no-result matches (P3) and 48610's chase (P9).

Reads outputs/phase2/match_state.csv, outputs/phase3/wp_leverage.csv, outputs/external/debuts.csv.
Writes outputs/phase3/pressure_weights.csv and 02_pressure_weights.md.
Run: .venv/bin/python analysis/p3_03_pressure_weights.py
"""
import numpy as np
import pandas as pd

from common import OUT, SUPPLIED_CTYPES, out_dir, phase_path, player_names

BOOST, FLOOR_BIG, FLOOR_GENTLE, FLOOR_DEBUT_BOWL = 1.5, 1.5, 1.0, 1.5
PP_DOTS, BIG_RRR, LOW_RRR, DEBUT_BAT_BALLS = 6, 10, 7, 10
KEYS = ["match_id", "innings", "innings_ball_num"]
L: list[str] = []


def say(s=""):
    s = str(s)
    print(s)
    L.append(s)


def load():
    s = pd.read_csv(phase_path("phase2") / "match_state.csv", low_memory=False)
    s = s.merge(pd.read_csv(phase_path("phase3") / "wp_leverage.csv")[KEYS + ["li"]], on=KEYS, how="left")
    s = s.sort_values(["match_date", "match_id", "innings", "innings_ball_num"]).reset_index(drop=True)
    deb = pd.read_csv(OUT / "external" / "debuts.csv")
    pairs = set()
    for col in ["T20I_debut_match_id", "IPL_debut_match_id"]:
        x = deb.dropna(subset=[col])
        pairs |= set(zip(x.player_id.astype(int), x[col].astype(int)))
    s["debut_bat"] = [(p, m) in pairs for p, m in zip(s.striker_id, s.match_id)]
    s["debut_bowl"] = [(p, m) in pairs for p, m in zip(s.bowler_id, s.match_id)]
    return s


def flags(s):
    reg = ~s.is_super_over
    # Balls the striker had faced before this one in the innings (wides are not faced)
    s["striker_faced_before"] = (s[s.faced].groupby(["match_id", "innings", "striker_id"]).cumcount()
                                 .reindex(s.index).fillna(0))
    # Batting side's dots so far in the powerplay (powerplay length scaled for shortened games, T4)
    in_pp = reg & (s.phase == "powerplay")
    d = s["dot"].where(in_pp, 0)
    s["pp_dots_before"] = d.groupby([s.match_id, s.innings]).cumsum() - d
    # Bowler's legal balls and runs so far in the match
    g = s.groupby(["match_id", "bowler_id"])
    s["bowler_legal_before"] = g.legal.cumsum() - s.legal
    first3 = s[s.bowler_legal_before < 3]   # deliveries up to and including the 3rd legal ball
    hit = first3.groupby(["match_id", "bowler_id"]).agg(
        bdry=("is_four", "any"), six=("is_six", "any"), runs=("conceded", "sum"))
    smashed = hit.bdry | hit.six | (hit.runs >= 8)
    s["smashed_early"] = pd.MultiIndex.from_arrays([s.match_id, s.bowler_id]).map(smashed).fillna(False).astype(bool)

    s["f_knockout"] = (s.knock_out == 1) & (s.li > 1)
    s["f_debut_bat"] = s.debut_bat & (s.striker_faced_before < DEBUT_BAT_BALLS) & (s.li > 1) & reg
    ppd = in_pp & (s.pp_dots_before >= PP_DOTS)
    s["f_pp_big"] = ppd & (s.innings == 2) & (s.start_rrr >= BIG_RRR)
    s["f_pp_gentle"] = ppd & ~s.f_pp_big & ~((s.innings == 2) & (s.start_rrr < LOW_RRR))
    s["f_debut_bowl"] = s.debut_bowl & s.smashed_early & s.bowler_legal_before.between(3, 5) & reg
    s["usable"] = s.li.notna() & ~s.no_result & s.state_ok
    return s


def weights(s):
    base = s.li.where(s.usable)
    boost_bat = np.where(s.f_knockout | s.f_debut_bat, BOOST, 1.0)   # not stacked (T10)
    boost_bowl = np.where(s.f_knockout, BOOST, 1.0)
    pw_bat = base * boost_bat
    pw_bat = np.where(s.f_pp_big, np.maximum(pw_bat, FLOOR_BIG), pw_bat)
    pw_bat = np.where(s.f_pp_gentle, np.maximum(pw_bat, FLOOR_GENTLE), pw_bat)
    pw_bowl = base * boost_bowl
    pw_bowl = np.where(s.f_debut_bowl, np.maximum(pw_bowl, FLOOR_DEBUT_BOWL), pw_bowl)
    s["pw_bat"] = np.where(s.usable, pw_bat, np.nan)
    s["pw_bowl"] = np.where(s.usable, pw_bowl, np.nan)
    return s


def report(s):
    u = s[s.usable]
    say("# Phase 3b: final pressure weights\n")
    say(f"Balls with a weight: {len(u):,} of {len(s):,} (left out: no-result matches {int(s.no_result.sum()):,}, "
        f"48610 chase {int((~s.state_ok).sum())}).\n")
    say("## How many balls each rule changes, and by how much\n")
    rows = []
    for name, f, side in [("Knockout x1.5 (LI > 1)", "f_knockout", "both"),
                          ("Debut batter, first 10 balls x1.5 (LI > 1)", "f_debut_bat", "bat"),
                          ("Powerplay 6+ dots, big chase, floor 1.5", "f_pp_big", "bat"),
                          ("Powerplay 6+ dots, other games, floor 1.0", "f_pp_gentle", "bat"),
                          ("Debut bowler smashed early, next 3 balls, floor 1.5", "f_debut_bowl", "bowl")]:
        x = u[u[f]]
        col = "pw_bowl" if side == "bowl" else "pw_bat"
        changed = x[col] != x.li
        rows.append({"rule": name, "side": side, "balls_flagged": len(x),
                     "balls_changed": int(changed.sum()), "share_of_all_balls_%": round(100 * changed.sum() / len(u), 2),
                     "avg_LI_before": round(x.li.mean(), 2), "avg_weight_after": round(x[col].mean(), 2),
                     "share_of_total_weight_added_%": round(100 * (x[col] - x.li).sum() / u[col].sum(), 2)})
    say("```\n" + pd.DataFrame(rows).to_string(index=False) + "\n```")
    say("`share_of_total_weight_added_%` = how much of all pressure weight in the data each rule adds. "
        "Small numbers mean no rule dominates; leverage still does most of the work.\n")
    say("## Final weights compared with plain leverage\n")
    say("```\n" + pd.DataFrame({"LI": u.li.describe(percentiles=[.5, .9, .99]),
                                "batting weight": u.pw_bat.describe(percentiles=[.5, .9, .99]),
                                "bowling weight": u.pw_bowl.describe(percentiles=[.5, .9, .99])}).round(2).to_string()
        + "\n```")
    say("Total weight by situation, batting side (share of all batting pressure weight):\n```\n" + (
        u.groupby(np.select([u.is_super_over, u.innings == 1], ["super over", "first innings"], "chase"))
        .pw_bat.sum() / u.pw_bat.sum() * 100).round(1).to_string() + "\n```")
    ex = u[u.f_pp_big].head(1)
    if len(ex):
        r = ex.iloc[0]
        say(f"\nExample, big-chase powerplay floor: match {r.match_id}, over {r.overid}, target {r.target:.0f}, "
            f"{int(r.pp_dots_before)} dots so far, LI {r.li:.2f} -> batting weight {r.pw_bat:.2f}.")


def main():
    s = weights(flags(load()))
    report(s)
    cols = KEYS + ["striker_id", "bowler_id", "li", "pw_bat", "pw_bowl", "usable", "f_knockout", "f_debut_bat",
                   "f_pp_big", "f_pp_gentle", "f_debut_bowl"]
    s[cols].to_csv(out_dir("phase3") / "pressure_weights.csv", index=False)
    (out_dir("phase3") / "02_pressure_weights.md").write_text("\n".join(L))
    say(f"\nWrote outputs/phase3/pressure_weights.csv ({len(s):,} balls).")


if __name__ == "__main__":
    main()
