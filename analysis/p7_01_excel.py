"""Phase 7b: shortlist workbook for the analyst (P27, 2026-11-18).

Sheets: main-list top 30 (batters, bowlers), emerging top 15 (watch-list players labelled Emerging, 10+ matches,
batters in positions 1-7), watch-list top 15 incl. limited-chance veterans (same rules), column guide, checks.
Every available column is included. Columns computed here with the same code for main and watch players:
consistency/pressure level/total impact/failure rate (p5_02 methods), clarity markers (p5_06, with the W1/W2
coding fixes from the review), pace/spin, over-band and batter-hand profiles, recency, opponent strength,
super-over evidence, Phase 5 baselines and public status.

Run after: x4, r_02/r_05 (--decision-pool restricted), r_06, p6_02..p6_06, p6_01, p6_05.
Writes outputs/final/RR_pressure_shortlist.xlsx.
Run: .venv/bin/python analysis/p7_01_excel.py
"""
import numpy as np
import pandas as pd

import p5_02_ranking_options as p2
import p5_03_wpa_rules as p3
import p5_06_clarity as clar
import p6_02_bounce as p62
from common import OUT, load

FIN, REV = OUT / "final", OUT / "review" / "regular_restricted"
KEYS = ["match_id", "innings", "innings_ball_num"]
N_MAIN, N_WATCH, MIN_WATCH_M = 30, 15, 10


# ---------------------------------------------------------------- shared player features
def base_balls():
    s = p3.balls()
    return s[s.innings.le(2) & ~s.no_result.fillna(False)]


def f_matches(s, side, ids):
    g = p3.per_match(s, side)
    g = g[g.pid.isin(ids)].copy()
    g["adj"] *= 100
    g["date"] = pd.to_datetime(g.date)
    return g


def methods(ids, side):
    v = p2.balls()
    v = v[v.innings.le(2) & ~v.no_result]
    pm = p2.per_match(v, side)
    o = p2.methods(pm[pm.pid.isin(ids)])
    return pd.DataFrame({"consistency_D_%": o["D_consistency_%"].round(1), "pressure_level_A": o.A_pressure_level.round(2),
                         "total_impact_E": o.E_total_pressure_impact.round(1), "failure_rate_G_%": o["G_failure_rate_%"].round(1)})


def clarity(ids, side):
    c = clar.balls()
    mk = (clar.batter_markers if side == "bat" else clar.bowler_markers)(c, ids)
    if side == "bowl":   # review fixes: 'other' no-balls count in W1; unknown delivery style is not a non-full-toss
        for lab, x in list(mk.items()):
            if lab.startswith("W1"):
                x = x.copy()
                x["wd_nb"] = x.extras_type.isin(["wide", "Overstep", "other"])
                mk[lab] = clar.resid(x, "wd_nb")
            else:
                mk[lab] = clar.resid(x[x.delivery_style.notna()], "full_toss")
    out = {}
    for lab, x in mk.items():
        t = clar.player_change(x)
        out["clarity " + lab] = (100 * t.change.where(t.size_hp >= clar.MIN_N.get(lab[:2], clar.MIN_HP))).round(2)
    return pd.DataFrame(out)


def profiles(s, ids, side):
    st = pd.read_csv(OUT / "phase2" / "match_state.csv", low_memory=False, usecols=KEYS + ["overid", "shortened"])
    meta = load("balls")[KEYS + ["pace_or_spin", "batting_type"]]
    vb = pd.read_csv(OUT / "phase4" / "ball_values.csv", usecols=KEYS + ["val_bat", "val_bowl"])
    pid_col, val, pw = ("striker_id", "val_bat", "pw_bat") if side == "bat" else ("bowler_id", "val_bowl", "pw_bowl")
    d = s[s.usable.fillna(False) & (s.faced & s.use_bat if side == "bat" else s.use_bowl)]
    d = d[d[pid_col].isin(ids)].merge(st, on=KEYS).merge(meta, on=KEYS).merge(vb, on=KEYS)
    d["pid"], d["w"] = d[pid_col], d[pw].clip(upper=15)
    d["wv"] = d.w * d[val]
    d["band"] = pd.cut(d.overid, [0, 10, 15, 20], labels=["overs 1-10", "overs 11-15", "overs 16-20"]).astype(str)
    axes = [("pace_or_spin", None), ("band", ~d.shortened)] if side == "bat" else [("band", ~d.shortened), ("batting_type", None)]
    out = {}
    for col, mask in axes:
        x = d if mask is None else d[mask]
        g = x.groupby(["pid", col]).agg(sw=("w", "sum"), swv=("wv", "sum"), n=("w", "size"))
        g["v"] = 100 * g.swv / g.sw.where(g.sw > 0)
        for lev in g.index.get_level_values(1).unique():
            name = {"Pace": "vs pace", "Spin": "vs spin", "RHB": "vs right-handers", "LHB": "vs left-handers"}.get(lev, lev)
            gg = g.xs(lev, level=1)
            out[f"{name}: pressure runs above exp /100"] = gg.v.round(1)
            out[f"{name}: balls"] = gg.n
    return pd.DataFrame(out)


def recency(g):
    yrs = (g.date.max() - g.date).dt.days / 365.25
    w = 0.5 ** (yrs / 2)
    rec = g[g.date >= "2025-01-01"].groupby("pid")
    return pd.DataFrame({"F_time_weighted (half-life 2y)": ((g.adj * w).groupby(g.pid).sum() / w.groupby(g.pid).sum()).round(2),
                         "F_2025_26": rec.adj.mean().round(2), "matches_2025_26": rec.size(),
                         "last_match": g.groupby("pid").date.max().dt.date.astype(str)})


def super_overs(role):
    so = pd.read_csv(OUT / "review" / f"{role}_super_overs.csv")
    if role == "batters":
        g = so.groupby("striker_id").agg(super_over_apps=("match_id", "nunique"), super_over_balls=("balls_faced", "sum"),
                                         super_over_runs=("bat_runs", "sum"))
    else:
        g = so.groupby("bowler_id").agg(super_over_apps=("match_id", "nunique"), super_over_balls=("legal_balls", "sum"),
                                        super_over_runs_conceded=("runs_conceded", "sum"), super_over_wickets=("bowler_wickets", "sum"))
    return g


def features(ids, side, role):
    s = base_balls()
    g = f_matches(s, side, ids)
    t = pd.DataFrame(index=pd.Index(ids, name="pid"))
    t["F_check"] = g.groupby("pid").adj.mean().round(2)
    d = s[(s.faced & s.use_bat) if side == "bat" else s.use_bowl]
    pidc = "striker_id" if side == "bat" else "bowler_id"
    d = d[d[pidc].isin(ids)]
    t["balls_in_F"] = d.groupby(pidc).size() if side == "bowl" else d.groupby(pidc).faced.sum()
    t["balls_per_match"] = (t.balls_in_F / g.groupby("pid").size()).round(1)
    if side == "bat":
        t["typical_batting_position"] = load("balls").groupby("striker_id").batting_order.median()
    t = t.join(methods(ids, side)).join(clarity(ids, side)).join(profiles(s, ids, side)).join(recency(g))
    if side == "bowl":
        bb = p62.scores(p62.player_matches(ids))
        t["bounce_back_raw (runs/100 after conceding a boundary, vs own normal)"] = bb.bounce.round(1)
        t["score_90F_10bounce (z units)"] = bb.score_10.round(3)
    oa = pd.read_csv(FIN / f"opponent_adjusted_{role}.csv", index_col=0)
    t["opp_strength_faced"] = oa.opp_strength_faced
    t["F_opp_adjusted"] = oa.F_opp_adjusted
    t = t.join(super_overs(role))
    for c in [c for c in t if c.startswith("super_over")]:
        t[c] = t[c].fillna(0).astype(int)
    # Phase 5 baselines (runs above expected per 100 balls) and public status
    p5 = pd.concat([pd.read_csv(OUT / "phase5" / f"{k}_{role}.csv", index_col="pid") for k in ["main", "watch"]])
    p5 = p5[~p5.index.duplicated()]
    keep = ["balls", "ipl_balls", "ipl_share_%", "debut", "label", "normal", "pressure", "delta", "pressure_matches",
            "pressure_match_win_%", "league_clutch_moments"] + (["bounce", "bounce_balls"] if side == "bowl" else [])
    p5 = p5[keep].rename(columns={"balls": "all_balls (incl. A-team, no-results)", "label": "phase5_label",
                                  "normal": "normal runs above exp /100", "pressure": "pressure runs above exp /100",
                                  "delta": "delta (pressure - normal)", "bounce": "bounce_back_shrunk_input", "bounce_balls": "bounce_balls"})
    av = pd.read_csv(OUT / "phase5" / "availability.csv").drop_duplicates("pid").set_index("pid")
    t = t.join(p5.round(2)).join(av[["country", "status"]].rename(columns={"status": "IPL 2027 status (info only)"}))
    return t


# ---------------------------------------------------------------- sheets
def main_sheet(role, side):
    pt = pd.read_csv(FIN / f"{role}_pick_table.csv", index_col="pid").sort_values("final_rank").head(N_MAIN)
    au = pd.read_csv(REV / f"{role}_audit.csv", index_col="pid")
    alt_cols = [c for c in au.columns if c not in {"name", "F", "consistency_pct", "matches", "strong_matches", "balls_per_match",
                                                  "typical_batting_position", "top10_pct", "top40_pct", "rank_p05", "rank_p95", "rank"}]
    alt = au[alt_cols].rank(ascending=False).add_prefix("alt rank: ").reindex(pt.index)
    sl = pd.read_csv(REV / f"{role}_shortlist.csv", index_col="pid")
    extra = pd.DataFrame({"top40_in_resamples_%": sl.top40_pct.round(0), "rank_p05": sl.rank_p05, "rank_p95": sl.rank_p95,
                          "shrunk_F": sl["shrink F"].round(2), "innings_balanced_F": sl["innings balanced"].round(2),
                          "alternative_top40_versions": sl.alternative_top40}).reindex(pt.index)
    f = features(pt.index, side, role)
    dup = [c for c in f if c in pt.columns]
    t = pt.join(extra).join(f.drop(columns=dup)).join(alt)
    return t


def watch_sheet(role, side, emerging_only):
    w = pd.read_csv(FIN / f"watch_{role}.csv", index_col="pid")
    w = w[(w.group == "watch") & (w.matches >= MIN_WATCH_M)]
    if emerging_only:
        w = w[w.label == "Emerging"]
    w = w.sort_values("score", ascending=False).head(N_WATCH)
    w.insert(0, "sheet_rank", range(1, len(w) + 1))
    w = w.rename(columns={"rank": "rank_in_full_watch_list", "score": "ranking_score (batters half-shrunk F last 4y; bowlers 90 half-shrunk F + 10 bounce, z)"})
    f = features(w.index, side, role)
    return w.join(f.drop(columns=[c for c in f if c in w.columns]))


GUIDE = {
    "final_rank": "Rank used for selection. Batters: half-shrunk F with rules over the last 4 years (matches since 18 Nov 2022) (P29). Bowlers: 90% z(shrunk F, all years) + 10% z(bounce-back) (P14e, P28).",
    "F_last_4y": "Batters: F on matches since 18 Nov 2022.", "matches_last_4y": "Batters: matches since 18 Nov 2022.",
    "half_shrunk_F_last_4y_used_in_final": "Batters: half-strength shrunk F over the last 4 years; feeds final_rank (P29).",
    "shrunk_F_used_in_final": "Bowlers: shrunk F that feeds final_rank (small samples pulled towards average).",
    "rank_observed_F_10%_bounce": "Bowlers: rank on observed F + 10% bounce-back (the previous final rank).",
    "rank": "Rank by observed F with rules, all years (main eligible pool).",
    "sheet_rank": "Rank within this sheet by the ranking score.",
    "rank_in_full_watch_list": "Rank among all watch-list players (before the 10-match filter).",
    "F": "HEADLINE. Win % added per match, pressure rules applied: sum over the player's balls of 100 x win-probability change x min(pressure weight,15)/leverage. Regular innings, no-result matches excluded. Bowlers: sign flipped (good bowling = positive).",
    "F_check": "F recomputed in this workbook script (should equal F).",
    "matches": "Matches contributing to F.",
    "vs_IPL_or_full_members": "Of those matches, how many were IPL or against full-member T20I teams.",
    "shrunk_rank": "Rank after empirical-Bayes shrinkage of F (small samples pulled to average). Big drop = result rests on few matches.",
    "shrunk_F": "F after shrinkage.",
    "rank_range_90": "90% range of rank over 1,000 resamples of whole matches (main) / 500 player-match resamples (watch).",
    "rank_p05": "5th percentile of resampled rank.", "rank_p95": "95th percentile of resampled rank.",
    "top10_in_resamples_%": "Share of resamples in which the player is top 10.",
    "top40_in_resamples_%": "Share of resamples in which the player is top 40.",
    "top10_in_alt_versions": "In how many of 14 alternative rule/score versions the player stays top 10 (see 'alt rank' columns).",
    "alternative_top40_versions": "Alternative versions (shrinkage, innings balance, per ball, consistency blend) that put the player in the top 40.",
    "assoc_adjusted_rank": "Rank after subtracting the estimated associate-opposition bonus (review r_06).",
    "opp_strength_faced": "Modelled schedule credit per match: strength of opponents faced relative to the average player in the data (positive = tougher). Column only (P26).",
    "opp_model_rank": "Rank by opponent-adjusted F (main pool). Column only (P26).",
    "F_opp_adjusted": "F + opp_strength_faced.",
    "consistency_D_%": "Share of high-pressure matches (pressure weight sum >= 10) where the player beat expected.",
    "pressure_level_A": "Pressure-weighted runs above expected per 100 balls.",
    "total_impact_E": "Sum of pressure-weighted runs above expected (rewards doing it often).",
    "failure_rate_%": "Share of high-pressure matches with a clearly bad outcome (lower is better).",
    "failure_rate_G_%": "Same as failure_rate_%, computed in this script.",
    "risky_shot_shift": "Change in share of risky strokes on high-pressure balls vs normal, same situation (pts per 100). The only repeatable clarity trait (T23).",
    "full_toss_change": "Change in full tosses per 100 legal balls under pressure (review-corrected).",
    "wides_noballs_change": "Change in wides+no-balls per 100 balls under pressure (review-corrected).",
    "bounce_back": "Bounce-back from Phase 5 (runs above expected per 100 on the rest of an over after conceding a boundary, minus normal).",
    "rank_with_10%_bounce": "Rank by 90% observed F + 10% bounce-back (sensitivity; final_rank now uses shrunk F, P28).",
    "rank_with_20%_bounce": "Rank by 80% F + 20% bounce-back (sensitivity).",
    "rank_time_weighted": "Rank by F with recent matches weighted more (half-life 2 years).",
    "rank_2025_26": "Rank by F using 2025-26 matches only (needs 8+ matches; blank otherwise).",
    "F_time_weighted (half-life 2y)": "F with recent matches weighted more.",
    "F_2025_26": "F in 2025-26 matches only.", "matches_2025_26": "Matches in 2025-26.", "last_match": "Date of last match in F.",
    "league_clutch_moments": "Top-1% win-probability-added league matches since Nov 2023 (evidence only, P18c).",
    "super_over_apps": "Super-over appearances (shown separately, not in F).",
    "flags": "Warnings: small sample, drops when shrunk, mostly associate opposition, little recent evidence, public notes.",
    "label": "Emerging = career debut 2024 or later; Limited-chance veteran = older player with 100-249 balls.",
    "group": "watch = 100-249 balls; main+watch = emerging with 250+ balls (ranked in main list).",
    "ipl_share_%": "Share of the player's balls that came in the IPL.",
    "half_shrunk_F": "F with half-strength shrinkage (P5b).", "half_shrunk_rank": "Rank by half_shrunk_F within the watch list.",
    "trust": "Shrinkage weight kept on the player's own F (1 = no shrinkage).",
    "typical_position": "Median batting position.", "typical_batting_position": "Median batting position.",
    "balls_in_F": "Balls faced (batters) / deliveries bowled (bowlers) contributing to F.", "balls_per_match": "Balls in F per match.",
    "country": "T20I team in the data (A-team if no T20I).",
    "IPL 2027 status (info only)": "Retention/availability from public reports; not used for ranking (P21b).",
    "normal runs above exp /100": "Phase 4/5 normal level (all balls).", "pressure runs above exp /100": "Phase 4/5 pressure-weighted level.",
    "delta (pressure - normal)": "Pressure minus normal: shown for completeness; found to be mostly luck (T20).",
}
GUIDE_PREFIX = {
    "alt rank: ": "Rank (main pool) under an alternative version of the score, used for sensitivity: ",
    "clarity ": "Clarity marker (T23): change under pressure vs normal in the same situation, per 100 chances: ",
    "vs pace": "Pressure-weighted runs above expected per 100 balls in this split, and balls in it.",
    "vs spin": "Pressure-weighted runs above expected per 100 balls in this split, and balls in it.",
    "overs ": "Pressure-weighted runs above expected per 100 balls in this over band (full-length innings).",
    "vs right": "Pressure-weighted runs above expected per 100 balls vs this batter hand (bowlers).",
    "vs left": "Pressure-weighted runs above expected per 100 balls vs this batter hand (bowlers).",
    "super_over": "Super-over evidence (not in F).",
}


def describe(col):
    if col in GUIDE:
        return GUIDE[col]
    for p, txt in GUIDE_PREFIX.items():
        if col.startswith(p):
            return txt + (col[len(p):] if txt.endswith(": ") else "")
    return "See ASSUMPTIONS_LOG.md (Phase 5 baseline / review output)."


def checks(sheets):
    rows = []
    av = pd.read_csv(OUT / "phase5" / "availability.csv")
    retired = set(av[av.exclude.notna()].pid)
    for name, t in sheets.items():
        rows.append([name, "No IPL retirees", "PASS" if not set(t.index) & retired else "FAIL", ""])
        if "F_check" in t and "F" in t:
            diff = (t.F - t.F_check).abs().max()
            rows.append([name, "F equals recomputed F (max abs diff)", "PASS" if diff < 0.01 else "FAIL", round(float(diff), 4)])
        if "watch" in name.lower() or "emerging" in name.lower():
            rows.append([name, "Watch players have 10+ matches", "PASS" if (t.matches >= MIN_WATCH_M).all() else "FAIL", int(t.matches.min())])
            if "Batters" in name:
                ok = (t.typical_position <= 7).all()
                rows.append([name, "Batting positions 1-7", "PASS" if ok else "FAIL", float(t.typical_position.max())])
            if "emerging" in name.lower():
                rows.append([name, "All labelled Emerging", "PASS" if (t.label == "Emerging").all() else "FAIL", ""])
        else:
            rows.append([name, "30 rows, ordered by final_rank 1-30", "PASS" if list(t.final_rank) == list(range(1, 31)) else "FAIL", ""])
    s = base_balls()
    rows.append(["pipeline", "No no-result balls in F inputs", "PASS" if not s.no_result.fillna(False).any() else "FAIL", ""])
    rows.append(["pipeline", "Super overs excluded from F", "PASS" if s.innings.le(2).all() else "FAIL", ""])
    log = (FIN / "rerun.log").read_text() if (FIN / "rerun.log").exists() else ""
    rows.append(["pipeline", "Re-run of x4, r_02, r_05, r_06, p6_02-p6_06, p6_01, p6_05, c_01, p5_06", "PASS" if "FAILED" not in log and log else "CHECK", "outputs/final/rerun.log"])
    for line in log.splitlines():
        if "random half reliability" in line or "early late" in line or "future n" in line or "max F vs pick" in line:
            rows.append(["re-run result", line[:60], "INFO", line[60:400]])
    return pd.DataFrame(rows, columns=["sheet / step", "check", "result", "detail"]).drop_duplicates()


def write(sheets, path):
    readme = pd.DataFrame({"": [
        "SupeRR Selector S2 - pressure shortlist (built " + pd.Timestamp.now().strftime("%Y-%m-%d %H:%M") + ")",
        "Main lists: top 30 by final_rank; eligible = 250+ balls, active 2025/26, all countries, IPL retirees excluded.",
        "Batters ranked by half-shrunk F over the last 4 years (P29); bowlers by 90% shrunk F (all years) + 10% bounce-back (P28). No-result matches and super overs are out of F.",
        "Emerging sheets: watch-list players (100-249 balls, active 2025/26) labelled Emerging (debut 2024+), 10+ matches; batters bat 1-7.",
        "Watch-list sheets: same rules, including limited-chance veterans.",
        "Emerging players with 250+ balls (e.g. Sooryavanshi) are in the main lists, not repeated.",
        "Uncertainty: shrunk rank, rank ranges, resample shares, alternative versions, recency and opponent columns, flags.",
        "Column guide sheet explains every column. Checks sheet lists the tests run before this shortlist.",
        "Private data: do not share outside the submission."]})
    guide = pd.DataFrame([(sh, c, describe(c)) for sh, t in sheets.items() for c in ["pid"] + list(t.columns)],
                         columns=["sheet", "column", "meaning"])
    guide.loc[guide.column == "pid", "meaning"] = "Player id in the supplied data."
    guide = guide.drop_duplicates(["column", "meaning"])
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        readme.to_excel(xw, sheet_name="Read me", index=False, header=False)
        for name, t in sheets.items():
            t.to_excel(xw, sheet_name=name)
        guide.to_excel(xw, sheet_name="Column guide", index=False)
        checks(sheets).to_excel(xw, sheet_name="Checks", index=False)
        for ws in xw.book.worksheets:
            if ws.title not in ("Read me",):
                ws.freeze_panes = "D2" if ws.title in sheets else "A2"
                ws.auto_filter.ref = ws.dimensions
                for cell in ws[1]:
                    cell.font = cell.font.copy(bold=True)
            for col in ws.columns:
                width = max(len(str(c.value)) if c.value is not None else 0 for c in col[:60])
                ws.column_dimensions[col[0].column_letter].width = min(max(width + 2, 8), 60)


def main():
    sheets = {
        "Batters - main top 30": main_sheet("batters", "bat"),
        "Bowlers - main top 30": main_sheet("bowlers", "bowl"),
        "Batters - emerging top 15": watch_sheet("batters", "bat", True),
        "Bowlers - emerging top 15": watch_sheet("bowlers", "bowl", True),
        "Batters - watch top 15": watch_sheet("batters", "bat", False),
        "Bowlers - watch top 15": watch_sheet("bowlers", "bowl", False),
    }
    path = FIN / "RR_pressure_shortlist.xlsx"
    write(sheets, path)
    for k, t in sheets.items():
        print(k, t.shape)
    print(checks(sheets).to_string(index=False, max_colwidth=90))
    print("wrote", path)


if __name__ == "__main__":
    main()
