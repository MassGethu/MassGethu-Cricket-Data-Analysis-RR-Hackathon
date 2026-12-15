"""Phase 8: interactive methodology dashboard (local file only, never published).

Reads the finished analysis outputs (outputs/phase*/, outputs/final/, outputs/review/, analysis/ASSUMPTIONS_LOG.md),
builds one JSON blob of player-level and aggregate tables, and injects it with the inlined plotly.js bundle into
analysis/templates/dashboard.html. Nothing is fetched from the network when the page opens.

Numbers that no file holds are computed here with the existing helpers (never re-derived formulas):
  - pressure-weight heatmap by over x wickets, share of weight by innings, and the "pressure balls carry F" share
    (p5_03_wpa_rules.balls / per_match);
  - pressure SR / economy for the whole main pool (p6_12_final_checks.ball_table / bat_stats / bowl_stats / pct);
  - per-season F for the combined top 25 and Ashutosh Sharma's per-match F (p6_10_old_vs_new.data);
  - shrinkage tau and median player variance for the slider (same formula as p6_09 / p6_07, checked against
    their saved trust values);
  - bowler score split into its shrunk-F part and bounce-back part (p6_07_bowler_shrunk.z).
Ball-level rows are only ever aggregated; none are embedded.

Writes outputs/dashboard/RR_pressure_dashboard.html and prints PASS/FAIL for every check (exits 1 on any FAIL).
Run: .venv/bin/python analysis/p8_01_dashboard.py
"""
import json
import re
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.offline

import p5_03_wpa_rules as p3
import p6_02_bounce as p62
import p6_07_bowler_shrunk as p607
import p6_09_batter_final as p69
import p6_10_old_vs_new as p610
import p6_12_final_checks as p612
from common import OUT, ROOT

FINAL, P3, P5 = OUT / "final", OUT / "phase3", OUT / "phase5"
TEMPLATE = Path(__file__).resolve().parent / "templates" / "dashboard.html"
DEST = OUT / "dashboard" / "RR_pressure_dashboard.html"
KEYS = ["match_id", "innings", "innings_ball_num"]

# P31: the submitted lists (analyst decision, ASSUMPTIONS_LOG P31). The page must show exactly these, in order.
SUBMITTED = {
    "batters": ["Vaibhav Sooryavanshi", "Ashutosh Sharma", "Virat Kohli", "Heinrich Klaasen", "Shreyas Iyer",
                "Abhishek Sharma", "Sai Sudharsan", "Phil Salt", "Suryakumar Yadav", "Tim David"],
    "bowlers": ["Rashid Khan", "Sunil Narine", "Mujeeb Ur Rahman", "Jasprit Bumrah", "Axar Patel", "Kuldeep Yadav",
                "Nathan Ellis", "Josh Hazlewood", "Varun Chakravarthy", "Abrar Ahmed"],
}
OVERRIDES = {
    "Nathan Ellis": {"replaces": "Taskin Ahmed",
                     "reason": "In for Taskin Ahmed: Taskin bowled only 16% of his balls at tough batters and falls "
                               "to 26th after the opponent correction (T35)."},
    "Abrar Ahmed": {"replaces": "Wanindu Hasaranga",
                    "reason": "In for Wanindu Hasaranga: Hasaranga had the worst pressure economy in the top 10 "
                              "(9.3, 51st percentile) and was in the top 10 in only 11% of reshuffles (T34)."},
}
# Flags to show (P31 + T34/T35). Narrative text; the numbers inside are checked against files below.
FLAGS = {
    "Ashutosh Sharma": "Rank rests on one innings: 55% of his total F came from one match; without it he is 13th.",
    "Phil Salt": "Faced the weakest attacks in the top 10 and dipped in 2026.",
    "Mujeeb Ur Rahman": "Low-strength opposition: 13% of his balls were against tough batters.",
    "Abrar Ahmed": "Low-strength opposition: 16% of his balls were against tough batters.",
    "Sameer Rizvi": "Big drop when shrunk: few matches, so the score is pulled hard towards average.",
    "Sufiyan Muqeem": "Big drop when shrunk: 1st on raw F, 28th once shrunk (only 17 matches).",
    "Haider Ali": "Only 1 pressure ball in the data, so pressure stats cannot be shown.",
}
# P7: how each tested situation was classified (narrative mapping of the decision text onto the candidate rows).
CAND_CLASS = [
    (r"^N1 ", "Accepted"), (r"^N2 ", "Accepted"), (r"^N3 New", "Accepted"), (r"^C2 Close 19th", "Accepted"),
    (r"^C10 ", "Accepted"), (r"^C1 TRUE", "Accepted"),
    (r"^C3 ", "Secondary"), (r"^C5 ", "Secondary"), (r"^N5 ", "Secondary"), (r"^C6 ", "Secondary"),
    (r"^C7 ", "Rejected"), (r"^C8 ", "Rejected"), (r"^N4 ", "Rejected"), (r"^N6 ", "Rejected"),
    (r"^C1 Debut \(first", "Rejected"), (r"^C2 19th", "Rejected"), (r"^C4 Last powerplay", "Rejected"),
    (r"^C2 Last over", "Rejected"),
]
FAILS: list[str] = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{('  -- ' + detail) if detail else ''}")
    if not ok:
        FAILS.append(name)


def rec(df):
    """DataFrame -> list of dicts with JSON-safe values (NaN -> None, numpy -> python)."""
    out = []
    for r in df.to_dict(orient="records"):
        row = {}
        for k, v in r.items():
            if v is None or (isinstance(v, float) and np.isnan(v)) or v is pd.NA:
                row[k] = None
            elif isinstance(v, (np.integer,)):
                row[k] = int(v)
            elif isinstance(v, (np.floating,)):
                row[k] = None if np.isnan(v) else round(float(v), 4)
            elif isinstance(v, float):
                row[k] = round(v, 4)
            elif isinstance(v, (np.bool_,)):
                row[k] = bool(v)
            else:
                row[k] = v
        out.append(row)
    return out


def num(s):
    return None if s.lower() == "nan" else float(s)


def md(path):
    return Path(path).read_text()


def section(text, start, end=None):
    i = text.index(start)
    j = text.index(end, i + len(start)) if end else len(text)
    return text[i:j]


# ---------------------------------------------------------------- data & cleaning
def data_tab(s):
    src = s.groupby("ctype").agg(competitions=("comp_id", "nunique"), matches=("match_id", "nunique"),
                                 balls=("match_id", "size"), first=("match_date", "min"), last=("match_date", "max"))
    src["years"] = src["first"].str[:4] + "–" + src["last"].str[:4]
    src = src.reindex(["IPL", "T20I", "A-team"]).reset_index()
    supplied_rows = len(pd.read_csv(ROOT / "ball_by_ball.csv", usecols=["match_id"]))
    n_matches_csv = len(pd.read_csv(ROOT / "matches.csv", usecols=["match_id"]))
    so = s[s.is_super_over]
    nr = s[s.no_result]
    issues = [
        {"issue": "No-result matches (rain, no winner)", "affected": f"{nr.match_id.nunique()} matches, {len(nr):,} balls",
         "id": "P3, T24", "handling": "Kept for each player's normal level, left out of F. The Astra review found they had "
                                     "leaked into F; fixed."},
        {"issue": "Rain-shortened matches", "affected": f"{s[s.shortened].match_id.nunique()} matches, "
                                                        f"{int(s.shortened.sum()):,} balls",
         "id": "P4, T3, T4", "handling": "Kept, using the revised overs and target. Powerplay and death overs scale "
                                         "with the scheduled length (10 overs: powerplay 3, death 2)."},
        {"issue": "Rain-stopped chase with a wrong stored target (match 48610)",
         "affected": f"1 chase, {int((~s.state_ok).sum())} balls",
         "id": "P9, P9b", "handling": "The stored target of 115 is the end-of-match DLS par, not the live target. "
                                      "The chase is left out of pressure but kept for baselines."},
        {"issue": "Super overs", "affected": f"{len(so)} balls in {so.match_id.nunique()} matches "
                                             f"({int((so.source == 'supplied').sum())} supplied + "
                                             f"{int((so.source == 'external').sum())} recovered)",
         "id": "P2, T8, P24, E2", "handling": "Shown separately as evidence, not in F. Two missing tied-match super "
                                              "overs were recovered from Cricsheet (exception E2)."},
        {"issue": "A-team events", "affected": f"{int((s.ctype == 'A-team').sum()):,} balls, "
                                               f"{s[s.ctype == 'A-team'].match_id.nunique()} matches",
         "id": "P1, P1b", "handling": "Used only for 'new' players with fewer than 10 IPL + T20I matches."},
        {"issue": "Abandoned matches with no deliveries", "affected": f"{n_matches_csv - s.match_id.nunique()} matches",
         "id": "G1", "handling": "Nothing to do: they contribute no balls."},
        {"issue": "Name / identity mismatches (e.g. Raja Khan = Cricsheet's Akif Raja)", "affected": "a few players",
         "id": "Validation log", "handling": "Matched by deliveries (100% agreement). Our own player_id and name are kept."},
        {"issue": "Afghanistan matches missing from Cricsheet", "affected": "82 of our matches unlinked (with A-team)",
         "id": "E1, P6", "handling": "Affects validation only. The supplied data has these matches and they are used."},
    ]
    return {"sources": rec(src), "issues": issues, "supplied_rows": supplied_rows, "analysis_rows": len(s),
            "external_rows": int((s.source == "external").sum()), "matches_with_balls": int(s.match_id.nunique()),
            "matches_csv": n_matches_csv}


# ---------------------------------------------------------------- defining pressure
def pressure_tab(s):
    c = pd.read_csv(OUT / "pressure" / "01_candidates.csv")

    def cls(x):
        for pat, lab in CAND_CLASS:
            if re.search(pat, x):
                return lab
        return None
    c["class"] = c.situation.map(cls)
    cand = c[c["class"].notna()][["situation", "perspective", "balls", "within_runs_x100", "within_dot_pct",
                                  "within_wkt_pct", "class"]]

    wp = pd.read_csv(P3 / "wp_cv.csv")
    t = md(P3 / "01_win_probability.md")
    calib = {}
    for inn in ["1", "2"]:
        block = section(t, f"Calibration of the chosen model, innings {inn}",
                        "Calibration of the chosen model, innings 2" if inn == "1" else "## 2.")
        rows = re.findall(r"\((\d\.\d), (\d\.\d)\]\s+(\d+)\s+([\d.]+)\s+([\d.]+)", block)
        calib[inn] = [{"bin": f"{a}–{b}", "balls": int(n), "predicted": float(p), "actual": float(q)}
                      for a, b, n, p, q in rows]

    # heatmap: average pressure weight (batting side) by over x wickets down, regular innings, usable balls
    u = s[s.usable.fillna(False) & s.innings.le(2)]
    hm = {}
    for inn in [1, 2]:
        d = u[u.innings == inn].groupby(["overid", "wkts_before"]).pw_bat.agg(["mean", "size"]).reset_index()
        hm[str(inn)] = rec(d.rename(columns={"overid": "over", "wkts_before": "wkts", "mean": "w", "size": "n"}))

    pw_md = md(P3 / "02_pressure_weights.md")
    rules = [{"rule": m[0].strip(), "side": m[1], "flagged": int(m[2]), "changed": int(m[3]), "pct_balls": float(m[4]),
              "li_before": float(m[5]), "w_after": float(m[6]), "pct_weight_added": float(m[7])}
             for m in re.findall(r"^\s*(.+?)\s+(both|bat|bowl)\s+(\d+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)$",
                                 pw_md, re.M)]
    flag_cols = {"Knockout": "f_knockout", "Debut batter": "f_debut_bat", "Powerplay 6+ dots, big": "f_pp_big",
                 "Powerplay 6+ dots, other": "f_pp_gentle", "Debut bowler": "f_debut_bowl"}
    for r in rules:
        col = next(v for k, v in flag_cols.items() if r["rule"].startswith(k))
        check(f"rule count matches pressure_weights.csv: {r['rule'][:30]}",
              int(s.loc[s.usable.fillna(False), col].fillna(False).sum()) == r["flagged"])

    # share of batting pressure weight: chase / first innings / super over
    w = s[s.usable.fillna(False)]
    grp = np.where(w.is_super_over, "Super over", np.where(w.innings == 2, "Chase", "First innings"))
    share = (100 * w.pw_bat.groupby(grp).sum() / w.pw_bat.sum()).round(1)
    share_md = dict(re.findall(r"^(chase|first innings|super over)\s+([\d.]+)$", pw_md, re.M))
    check("weight share matches 02_pressure_weights.md",
          abs(share["Chase"] - float(share_md["chase"])) < .15 and abs(share["First innings"] - float(share_md["first innings"])) < .15,
          f"chase {share['Chase']} vs {share_md['chase']}")

    over_cap = int((s.pw_bat.clip(lower=0).gt(p3.CAP) | s.pw_bowl.gt(p3.CAP)).sum())
    cap = {"cap": p3.CAP, "balls_over_cap": over_cap, "max_weight": round(float(s[["pw_bat", "pw_bowl"]].max().max()), 1),
           "pct_balls": round(100 * over_cap / int(s.usable.fillna(False).sum()), 2)}
    return {"candidates": rec(cand), "wp_cv": rec(wp), "calibration": calib, "heatmap": hm, "rules": rules,
            "share": {k: float(v) for k, v in share.items()}, "cap": cap}


def concentration(b):
    """Share of balls with pressure weight >= 1.5 and the share of F (sum of |rule-adjusted WPA|) they carry."""
    b = b[b.innings.le(2) & ~b.no_result.fillna(False)]
    out = {}
    for side in ["bat", "bowl"]:
        if side == "bat":
            d = b[b.faced & b.use_bat & b.real]
            contrib, w = (d.wpa * d.boost_bat).abs(), d.pw_bat
        else:
            d = b[b.use_bowl & b.real]
            contrib, w = (d.wpa * d.boost_bowl).abs(), d.pw_bowl
        hi = w >= p612.PRESS
        out[side] = {"pct_balls": round(100 * hi.mean(), 1), "pct_F": round(100 * contrib[hi].sum() / contrib.sum(), 1)}
    return out


def worked_example(b, ms):
    """One real high-leverage ball: Ashutosh Sharma's biggest ball in his best match (40697)."""
    d = b[(b.striker_id == 8101) & (b.match_id == 40697) & b.faced & b.use_bat & b.real].copy()
    d["contrib"] = 100 * d.wpa * d.boost_bat
    r = d.loc[d.contrib.idxmax()]
    k = (ms.match_id == r.match_id) & (ms.innings == r.innings) & (ms.innings_ball_num == r.innings_ball_num)
    m = ms[k].iloc[0]
    wl = pd.read_csv(P3 / "wp_leverage.csv", usecols=KEYS + ["wp_before", "wp_after"])
    wl = wl[(wl.match_id == r.match_id) & (wl.innings == r.innings) & (wl.innings_ball_num == r.innings_ball_num)].iloc[0]
    match_F = 100 * d.wpa.mul(d.boost_bat).sum()
    return {"player": "Ashutosh Sharma", "date": m.match_date, "comp": m.comp_name, "over": int(m.overid),
            "ball": int(m.over_ball_num), "score": f"{int(m.score_before)}/{int(m.wkts_before)}",
            "target": None if pd.isna(m.target) else int(m.target), "balls_left": int(m.balls_left),
            "runs": int(m.runs), "four": bool(m.is_four), "six": bool(m.is_six),
            "wp_before": round(float(wl.wp_before), 3), "wp_after": round(float(wl.wp_after), 3),
            "wpa": round(float(r.wpa), 4), "li": round(float(r.li), 2), "pw": round(float(r.pw_bat), 2),
            "boost": round(float(r.boost_bat), 2), "contrib": round(float(r.contrib), 2),
            "match_F": round(float(match_F), 1)}


# ---------------------------------------------------------------- performance
def methods_tab():
    t2 = md(P5 / "02_ranking_options.md")
    methods = {}
    for role, a, z in [("batters", "## Batters", "## Bowlers"), ("bowlers", "## Bowlers", None)]:
        blk = section(t2, a, z)
        methods[role] = [{"method": m[0], "split_half": float(m[1]), "full_length": float(m[2])}
                         for m in re.findall(r"^([A-I]_\S+)\s+(-?[\d.]+)\s+(-?[\d.]+)$", blk, re.M)]
    t1 = md(P5 / "01_ratings.md")
    delta = {}
    for side, role in [("bat", "batters"), ("bowl", "bowlers")]:
        m = re.search(rf"- {side}: normal r=(-?[\d.]+) \((-?[\d.]+)\); pressure r=(-?[\d.]+) \((-?[\d.]+)\); "
                      rf"delta r=(-?[\d.]+) \((-?[\d.]+)\)", t1)
        tr = {k: float(v) for k, v in re.findall(rf"- {side} (normal|pressure|delta): .*?median trust ([\d.]+)", t1)}
        spread = {k: (float(a), float(b)) for k, a, b in
                  re.findall(rf"- {side} (normal|pressure|delta): average -?[\d.]+, true-skill spread \(sd\) ([\d.]+), "
                             rf"typical noise \(sd\) ([\d.]+)", t1)}
        delta[role] = {"normal_full": float(m.group(2)), "pressure_full": float(m.group(4)),
                       "delta_full": float(m.group(6)), "trust": tr, "spread": spread}
    t3 = md(P5 / "03_wpa_rules.md")
    blk = section(t3, "Reliability (full-length) and players in common with F with rules")
    blends = [{"method": m[0].strip(), "bat_rel": float(m[1]), "bat_top10": float(m[2]), "bowl_rel": float(m[6]),
               "bowl_top10": float(m[7])}
              for m in re.findall(r"^(F with rules|D\+F 50/50|D\+F 70/30|I = A\+D\+F equal|I weighted F 50, D 25, A 25|D alone)"
                                  r"\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)$",
                                  blk, re.M)]
    t6 = md(P5 / "06_clarity.md")
    clarity = [{"marker": m[0].strip(), "effect": float(m[1]), "range": f"{m[2]} to {m[3]}", "players": int(m[4]),
                "repeat": float(m[5]), "repeat_range": f"{m[6]} to {m[7]}", "link_F": float(m[8])}
               for m in re.findall(r"^([BW]\d [A-Za-z0-9 +/-]+?)\s{2,}(-?[\d.]+)\s+(-?[\d.]+) to (-?[\d.]+)\s+(\d+)\s+(-?[\d.]+)\s+"
                                   r"(-?[\d.]+) to (-?[\d.]+)\s+(-?[\d.]+)$", t6, re.M)]
    check("clarity: 5 batter + 2 bowler markers parsed", len(clarity) == 7, str(len(clarity)))
    return {"methods": methods, "delta": delta, "blends": blends, "clarity": clarity}


def shrink_params(main_ids):
    """tau and median per-match variance, exactly as p6_09 (batters, half strength) and p6_07 (bowlers, full)."""
    out = {}
    gb = p69.window_matches(main_ids["batters"])
    t = (100 * gb.adj).groupby(gb.pid).agg(["mean", "var", "count"])
    t = t[t["count"] >= p69.MIN_M]
    noise = t["var"] / t["count"]
    tau = max(0.0, t["mean"].var() - noise.mean())
    trust_half = 1 - p69.STRENGTH * (1 - tau / (tau + noise))
    saved = pd.read_csv(FINAL / "batters_final_score.csv", index_col="pid").trust_half
    check("batter trust recomputed = batters_final_score.csv", (trust_half.round(3) - saved.reindex(trust_half.index)).abs().max() < 2e-3)
    out["batters"] = {"tau": round(float(tau), 3), "median_var": round(float(t["var"].median()), 2),
                      "mean": round(float(t["mean"].mean()), 3), "strength": p69.STRENGTH,
                      "median_matches": int(t["count"].median())}
    gw = p62.player_matches(main_ids["bowlers"])
    _, trust = p607.shrink(gw)
    t = (100 * gw.adj).groupby(gw.pid).agg(["mean", "var", "count"])
    noise = t["var"] / t["count"]
    tau = max(0.0, t["mean"].var() - noise.mean())
    check("bowler trust recomputed = p6_07.shrink", np.allclose(tau / (tau + noise), trust.reindex(noise.index)))
    saved = pd.read_csv(FINAL / "bowlers_final_score.csv", index_col="pid").trust
    check("bowler trust = bowlers_final_score.csv", (trust - saved.reindex(trust.index)).abs().max() < 1e-6)
    out["bowlers"] = {"tau": round(float(tau), 3), "median_var": round(float(t["var"].median()), 2),
                      "mean": round(float(t["mean"].mean()), 3), "strength": 1.0,
                      "median_matches": int(t["count"].median())}
    return out


# ---------------------------------------------------------------- validation
def validation_tab():
    t = md(FINAL / "15_old_vs_new.md")
    det = pd.read_csv(FINAL / "old_vs_new_detail.csv")
    means = det.groupby(["role", "test", "version"]).value.mean()
    ovn = {}
    for role, a, z in [("batters", "## Batters", "## Bowlers"), ("bowlers", "## Bowlers", None)]:
        blk = section(t, a, z)
        rows = [{"test": m[0].strip(), "old": float(m[1]), "new": float(m[2]), "better": m[3]}
                for m in re.findall(r"^(T\d[^\n]*?)\s+(-?[\d.]+)\s+(-?[\d.]+)\s+(new|old|same)$", blk, re.M)]
        for r in rows:
            if (role, r["test"], "old") in means.index:
                for v in ["old", "new"]:
                    check(f"T32 {role} {r['test']} {v} = old_vs_new_detail.csv (3 dp)",
                          round(means[(role, r["test"], v)], 3) == r[v], f"{means[(role, r['test'], v)]:.4f} vs {r[v]}")
        ovn[role] = rows
    t = md(FINAL / "14_window_shrink.md")
    ws = {}
    for role, a, z in [("batters", "## Batters", "## Bowlers"), ("bowlers", "## Bowlers", None)]:
        blk = section(t, a, z)
        ws[role] = [{"version": m[0].strip(), "repeat": num(m[1]), "predict": num(m[2]), "top10_same": num(m[3]),
                     "top30_same": num(m[4])}
                    for m in re.findall(r"^((?:all years|last 4 years), \w+ ?\w*)\s+([\d.]+|NaN)\s+([\d.]+|NaN)\s+"
                                        r"([\d.]+|NaN)\s+([\d.]+|NaN)$", blk, re.M)]
    t = md(P5 / "04_reliability_tests.md")
    rel = {}
    for role, a, z in [("batters", "## Batters", "## Bowlers"), ("bowlers", "## Bowlers", None)]:
        blk = section(t, a, z)
        rel[role] = [{"test": m[0].strip(), "final": float(m[1]), "F": float(m[2]), "D": float(m[3]), "A": float(m[4]),
                      "E": float(m[5])}
                     for m in re.findall(r"^(T\d [^\n]+?)\s+(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+)$",
                                         blk, re.M)]
    return {"old_new": ovn, "window": ws, "reliability": rel}


# ---------------------------------------------------------------- players
def players(main_ids, top, pick, seasons_g):
    s = p612.ball_table()
    out = {}
    for side, role in [("bat", "batters"), ("bowl", "bowlers")]:
        ids = main_ids[role]
        tp = top[role]
        watch = pd.read_csv(FINAL / f"watch_{role}.csv", index_col="pid")
        all_ids = ids.union(tp.index).union(watch.index)
        st = (p612.bat_stats if side == "bat" else p612.bowl_stats)(s, all_ids)
        pb = "press_balls_4y" if side == "bat" else "press_balls"
        few = st[pb].fillna(0) < p612.MIN_PRESS_BALLS
        st.loc[few, [c for c in st.columns if c.startswith("press_") and c != pb]] = np.nan
        pool = st.reindex(ids)
        metrics = ([("SR_4y", False), ("press_SR_4y", False), ("press_balls_per_out_4y", False), ("SR_all", False),
                    ("press_boundary_%_4y", False)] if side == "bat" else
                   [("economy", True), ("press_economy", True), ("press_dot_%", False), ("press_balls_per_wkt", True),
                    ("dot_%", False)])
        for c, low in metrics:
            st[c + "_pctile"] = p612.pct(st[c], pool[c], low)
        # cross-check with saved final checks
        fc = pd.read_csv(FINAL / f"final_checks_{role}.csv", index_col="pid")
        k = "press_SR_4y" if side == "bat" else "press_economy"
        diff = (st[k].reindex(fc.index).round(1) - fc[k]).abs().max()
        check(f"{role} pressure stats recomputed = final_checks_{role}.csv", not diff > 0.051, f"max diff {diff}")
        pk = pick[role]
        opp_pct = p612.pct(pk.opp_strength_faced, pk.opp_strength_faced, False)

        # bowler score split (main pool)
        parts = None
        if side == "bowl":
            fs = pd.read_csv(FINAL / "bowlers_final_score.csv", index_col="pid")
            parts = pd.DataFrame({"part_F": 0.9 * p607.z(fs.shrunk_F), "part_bounce": 0.1 * p607.z(fs.bounce)})
            check("bowler score parts add up to shrunk_90_10", np.allclose(parts.sum(axis=1), fs.shrunk_90_10, atol=1e-9))
            fsb = fs
        else:
            fsb = pd.read_csv(FINAL / "batters_final_score.csv", index_col="pid")

        def row(pid, base):
            r = dict(base)
            r["pid"] = int(pid)
            for c in st.columns:
                v = st.at[pid, c] if pid in st.index else np.nan
                r[c] = v
            if pid in pk.index:
                p = pk.loc[pid]
                for c in ["country", "final_rank", "F", "matches", "opp_strength_faced", "opp_model_rank", "flags",
                          "consistency_D_%", "rank_2025_26", "shrunk_rank", "league_clutch_moments", "super_over_apps"]:
                    r.setdefault(c, p[c])
                r["pool_rank"] = p.final_rank
                r["opp_pctile"] = opp_pct.get(pid)
                if side == "bowl":
                    r["bounce_back"] = p.bounce_back
            if pid in fsb.index:
                f = fsb.loc[pid]
                if side == "bat":
                    r.update({"F_4y": f.F_4y, "matches_4y": f.matches_4y, "trust": f.trust_half,
                              "shrunk": f.half_shrunk_F_4y})
                else:
                    r.update({"F_all": f.F, "trust": f.trust, "shrunk": f.shrunk_F, "bounce": f.bounce,
                              "part_F": parts.at[pid, "part_F"], "part_bounce": parts.at[pid, "part_bounce"],
                              "main_score": f.shrunk_90_10})
            nm = r.get("name")
            if nm in FLAGS:
                r["flag_note"] = FLAGS[nm]
            return r

        # top 25 (combined pool)
        top_rows = []
        for pid, t in tp.iterrows():
            base = {"name": t["name"], "list": t["list"], "final_rank": int(t["rank"]), "score": t.score,
                    "matches": t.matches, "rank_range_90": t.rank_range_90,
                    "top10_pct": t["top10_in_resamples_%"], "main_list_rank": t.main_list_rank}
            r = row(pid, base)
            if pid in fc.index:
                for c in ["rank_without_best_1", "rank_without_best_2", "rank_without_best_3"]:
                    r[c] = fc.at[pid, c]
            r["seasons"] = seasons_g[role]["players"].get(int(pid))
            top_rows.append(r)
        # extra: Krunal Pandya for comparisons (bowlers), as in p6_12 EXTRA
        extra = []
        for nm in p612.EXTRA[role]:
            pid = pk.index[pk.name == nm][0]
            r = row(pid, {"name": nm, "list": "main", "final_rank": None, "score": None,
                          "matches": pk.at[pid, "matches"], "rank_range_90": fc.at[pid, "rank_range_90"],
                          "top10_pct": fc.at[pid, "top10_in_resamples_%"], "main_list_rank": pk.at[pid, "final_rank"]})
            for c in ["rank_without_best_1", "rank_without_best_2", "rank_without_best_3"]:
                r[c] = fc.at[pid, c]
            r["extra"] = True
            extra.append(r)
        pool_rows = [row(pid, {"name": p["name"], "final_rank": int(p.final_rank), "score": None,
                               "matches": p.matches, "rank_range_90": p.rank_range_90,
                               "top10_pct": p["top10_in_resamples_%"], "list": "main"})
                     for pid, p in pk.sort_values("final_rank").iterrows()]
        watch_rows = [row(pid, {"name": w["name"], "final_rank": int(w["rank"]), "label": w.label, "group": w.group,
                                "matches": w.matches, "balls": w.balls, "F": w.F, "score": w.score,
                                "rank_range_90": w.rank_range_90, "list": "watch"})
                      for pid, w in watch.iterrows()]
        out[role] = {"top": [{k: v for k, v in r.items()} for r in top_rows], "extra": extra, "pool": pool_rows,
                     "watch": watch_rows}
        for k in ["top", "extra", "pool", "watch"]:
            out[role][k] = rec(pd.DataFrame(out[role][k]).astype(object))
            # seasons survive as lists through astype(object)
    return out


def seasons(main_ids, top):
    """Per-season F per match for the combined top 25, and the all-player average per season."""
    out = {}
    for side, role in [("bat", "batters"), ("bowl", "bowlers")]:
        ids = main_ids[role].union(top[role].index)
        g = p610.data(side, ids)
        g["yr"] = g.date.str[:4]
        g["F"] = 100 * g.adj
        avg = g[g.pid.isin(main_ids[role])].groupby("yr").F.mean().round(2)
        pl = {}
        for pid in top[role].index:
            d = g[g.pid == pid].groupby("yr").F.agg(["mean", "size"]).round(2)
            pl[int(pid)] = [{"yr": y, "F": float(r["mean"]), "m": int(r["size"])} for y, r in d.iterrows()]
        out[role] = {"avg": [{"yr": y, "F": float(v)} for y, v in avg.items()], "players": pl}
    return out


def ashutosh():
    g = p610.data("bat", pd.Index([8101]))
    g = g[g.date >= p610.CUT4]
    f = (100 * g.adj).sort_values(ascending=False).round(1)
    share = 100 * f.iloc[0] / f.sum()
    check("Ashutosh best match = 123.5 and 55% of total (17_final_checks.md)",
          f.iloc[0] == 123.5 and round(share) == 55, f"{f.iloc[0]} / {share:.1f}%")
    return {"F": f.tolist(), "share_best": round(float(share), 1), "matches": int(len(f))}


def overrides_tab():
    dd = pd.read_csv(FINAL / "deep_dive_opponents_bowlers.csv", index_col=0)
    taskin = dd.loc[["Taskin Ahmed", "Nathan Ellis", "Krunal Pandya", "Abrar Ahmed"]].reset_index(names="name")
    fc = pd.read_csv(FINAL / "final_checks_bowlers.csv")
    has = fc[fc.name.isin(["Wanindu Hasaranga", "Abrar Ahmed"])]
    db = pd.read_csv(FINAL / "deep_dive_opponents_batters.csv", index_col=0).reset_index(names="name")
    ddb = dd.reset_index(names="name")
    check("Taskin: 16% of balls vs tough, pressure value -167.8 (T35)",
          dd.at["Taskin Ahmed", "%_balls_vs_tough"] == 16 and dd.at["Taskin Ahmed", "pressure_value_vs_tough"] == -167.8)
    oa = pd.read_csv(FINAL / "opponent_adjusted_bowlers.csv")
    trk = oa.loc[oa.name == "Taskin Ahmed", "rank_adj_main"].iloc[0]
    check("Taskin 26th after opponent correction", trk == 26, str(trk))
    return {"taskin": rec(taskin), "hasaranga": rec(has), "bat_opp": rec(db), "bowl_opp": rec(ddb)}


# ---------------------------------------------------------------- decisions timeline
def timeline():
    text = (ROOT / "analysis" / "ASSUMPTIONS_LOG.md").read_text()
    rows, section_name = [], ""
    for line in text.splitlines():
        if line.startswith("## "):
            section_name = line[3:].strip()
        m = re.match(r"^\| ([A-Z]{1,2}\d+[a-z]?) \|(.*)\|\s*$", line)
        if not m:
            continue
        cells = [c.strip() for c in m.group(2).split("|")]
        status = cells[-1]
        summ = re.sub(r"[*`]", "", cells[0])
        st = re.sub(r"[*`]", "", status)
        st_short = ("Decided" if "DECIDED" in st.upper() else "Validated" if "Validated" in st else
                    "Pending" if "PENDING" in st.upper() else "Adopted" if "Adopted" in st else st[:30] or "Recorded")
        blob = line
        ph = re.search(r"\bp(\d)_\d\d", blob) or re.search(r"Phase (\d)", blob)
        phase = 8 if m.group(1).startswith("DB") else int(ph.group(1)) if ph else (1 if m.group(1)[0] in "DG" else None)
        rows.append({"id": m.group(1), "kind": "Dashboard" if m.group(1).startswith("DB") else {"D": "Data", "G": "Data gap", "P": "Decision", "T": "Test / technical"}
                     .get(m.group(1)[0], "Other"), "summary": summ[:260] + ("…" if len(summ) > 260 else ""),
                     "status": st_short, "detail": st[:400] + ("…" if len(st) > 400 else ""), "phase": phase,
                     "section": section_name})
    for m in re.finditer(r"^- (\d{4}-\d\d-\d\d) \((E\d), ([^)]+)\): (.+)$", text, re.M):
        rows.append({"id": m.group(2), "kind": "Exception", "summary": f"{m.group(3)}: {m.group(4)[:240]}…",
                     "status": "Validated", "detail": "", "phase": 1, "section": "Validation log"})
    return rows


# ---------------------------------------------------------------- main
def main():
    ms = pd.read_csv(OUT / "phase2" / "match_state.csv", low_memory=False,
                     usecols=KEYS + ["comp_id", "comp_name", "ctype", "match_date", "no_result", "state_ok", "source",
                                     "is_super_over", "shortened", "overid", "over_ball_num", "wkts_before",
                                     "score_before", "balls_left", "target", "runs", "is_four", "is_six"])
    pw = pd.read_csv(P3 / "pressure_weights.csv")
    s = ms.merge(pw, on=KEYS, how="left")
    b = p3.balls()

    av = pd.read_csv(P5 / "availability.csv")
    main_ids, top, pick = {}, {}, {}
    for role in ["batters", "bowlers"]:
        m = pd.read_csv(P5 / f"main_{role}.csv", index_col=0)
        ex = set(av[(av.list == f"main_{role}") & av.exclude.notna()].pid)
        main_ids[role] = m.index[~m.index.isin(ex)]
        top[role] = pd.read_csv(FINAL / f"final_top10_{role}.csv", index_col="pid")
        pick[role] = pd.read_csv(FINAL / f"{role}_pick_table.csv", index_col="pid")
        check(f"{role} main pool ids = pick table ids", set(main_ids[role]) == set(pick[role].index))

    t16 = md(FINAL / "16_final_top10.md")
    pools = {role: tuple(map(int, re.search(rf"## {role.capitalize()} \((\d+) main \+ (\d+) watch", t16).groups()))
             for role in ["batters", "bowlers"]}

    data = {"built": date.today().isoformat()}
    data["data"] = data_tab(s)
    by = s.groupby("ctype")
    data["kpi"] = {"balls": data["data"]["analysis_rows"], "supplied_balls": data["data"]["supplied_rows"],
                   "recovered_balls": data["data"]["external_rows"], "matches": data["data"]["matches_with_balls"],
                   "split_matches": {k: int(v) for k, v in by.match_id.nunique().items()},
                   "split_balls": {k: int(v) for k, v in by.size().items()},
                   "pool_bat": len(pick["batters"]), "pool_bowl": len(pick["bowlers"]),
                   "watch_bat": pools["batters"][1], "watch_bowl": pools["bowlers"][1]}
    data["pressure"] = pressure_tab(s)
    data["pressure"]["concentration"] = concentration(b)
    data["pressure"]["example"] = worked_example(b, ms)
    data["perf"] = methods_tab()
    data["perf"]["shrink"] = shrink_params(main_ids)
    data["validation"] = validation_tab()
    sz = seasons(main_ids, top)
    data["seasons_avg"] = {r: sz[r]["avg"] for r in sz}
    data["players"] = players(main_ids, top, pick, sz)
    data["ashutosh"] = ashutosh()
    data["overrides"] = overrides_tab()
    data["timeline"] = timeline()

    # submitted lists
    sub = {}
    for role in ["batters", "bowlers"]:
        t = top[role]
        cards = []
        for i, nm in enumerate(SUBMITTED[role], 1):
            r = t[t.name == nm].iloc[0]
            pid = int(r.name)
            cards.append({"pos": i, "name": nm, "pid": pid, "country": pick[role].at[pid, "country"],
                          "score": float(r.score), "score_rank": int(r["rank"]), "rank_range_90": r.rank_range_90,
                          "top10_pct": float(r["top10_in_resamples_%"]),
                          "override": OVERRIDES.get(nm), "flag": FLAGS.get(nm)})
        sub[role] = cards
        scored = [x for x in t.name.head(10) if x not in [o["replaces"] for o in OVERRIDES.values()]]
        kept = [x for x in SUBMITTED[role] if x not in OVERRIDES]
        check(f"{role}: non-override picks keep the score order of final_top10", scored == kept)
    data["submitted"] = sub

    # ---------------------------------------------------------------- checks on the data blob
    check("1 submitted batters = P31 list", [c["name"] for c in sub["batters"]] == SUBMITTED["batters"])
    check("1 submitted bowlers = P31 list", [c["name"] for c in sub["bowlers"]] == SUBMITTED["bowlers"])
    k = data["kpi"]
    check("2 balls in analysis table = 201,018", k["balls"] == 201018, f"{k['balls']:,}")
    check("2 supplied ball_by_ball rows = 200,999 (+19 recovered super-over balls)",
          k["supplied_balls"] == 200999 and k["recovered_balls"] == 19 and k["supplied_balls"] + 19 == k["balls"])
    check("2 pools 162 / 180", (k["pool_bat"], k["pool_bowl"]) == (162, 180) and
          pools["batters"][0] == 162 and pools["bowlers"][0] == 180)
    check("2 watch added 45 / 36", (k["watch_bat"], k["watch_bowl"]) == (45, 36))
    sh = data["pressure"]["share"]
    check("chases carry 61.8% of batting weight", sh["Chase"] == 61.8, str(sh))
    wp = pd.read_csv(P3 / "wp_cv.csv")
    ch = wp[wp.model == "backwards + calibrated (chosen)"].set_index("innings")
    check("WP log loss 0.642 / 0.397, AUC 0.69 / 0.90",
          round(ch.at["1", "log_loss"], 3) == 0.642 and round(ch.at["2", "log_loss"], 3) == 0.397 and
          round(ch.at["1", "auc"], 2) == 0.69 and round(ch.at["2", "auc"], 2) == 0.90)
    check("delta trust ~ 0 (01_ratings.md)", data["perf"]["delta"]["batters"]["trust"]["delta"] == 0.0 and
          data["perf"]["delta"]["bowlers"]["trust"]["delta"] == 0.0)
    for role in ["batters", "bowlers"]:
        n = len(data["validation"]["old_new"][role])
        check(f"3 T32 {role}: all 14 test rows parsed (player-count rows skipped)", n == 14, str(n))
    print("pressure balls / F share:", data["pressure"]["concentration"])

    # ---------------------------------------------------------------- render
    blob = json.dumps(data, ensure_ascii=False, separators=(",", ":"), default=str)
    if "NaN" in re.findall(r"\bNaN\b", blob):
        check("no NaN in JSON", False)
    html = TEMPLATE.read_text()
    html = html.replace("/*__PLOTLY__*/", plotly.offline.get_plotlyjs().replace("</script", "<\\/script").replace("\ufffd", "\\uFFFD"))
    html = html.replace("/*__DATA__*/null", blob.replace("</", "<\\/"))
    DEST.parent.mkdir(parents=True, exist_ok=True)
    DEST.write_text(html)

    # ---------------------------------------------------------------- checks on the page
    urls = re.findall(r"""(?:src|href)\s*=\s*["']([^"']*)["']""", html.split("<script>", 2)[0] + html.rsplit("</script>", 2)[-1] + html.split("const D=", 1)[1])
    bad = [u for u in urls if not u.startswith("#")]
    check("4 no src/href other than # anchors", not bad, ", ".join(bad[:5]))
    lib = re.findall(r"""(?:src|href)\s*=\s*["'](https?://[^"'/]+)""", plotly.offline.get_plotlyjs())
    print(f"INFO  plotly bundle holds {len(lib)} inert attribution links (logo / map tiles, never rendered here: "
          f"no map charts, logo off): {sorted(set(lib))}")

    def longest(o):
        if isinstance(o, list):
            return max([len(o)] + [longest(x) for x in o])
        if isinstance(o, dict):
            return max([0] + [longest(v) for v in o.values()])
        return 0
    n = longest(data)
    check("5 largest embedded array < 5,000 rows", n < 5000, f"{n} rows")
    mb = DEST.stat().st_size / 1e6
    check("6 file size < 10 MB", mb < 10, f"{mb:.2f} MB")
    for role in ["batters", "bowlers"]:
        for nm in SUBMITTED[role]:
            check(f"1 page contains {nm}", nm in html)
    print(f"\nWrote {DEST} ({mb:.2f} MB)")
    if FAILS:
        print(f"\n{len(FAILS)} check(s) FAILED:", *FAILS, sep="\n  ")
        sys.exit(1)
    print("All checks PASS (check 7, browser rendering, is run in the in-app browser).")


if __name__ == "__main__":
    main()
