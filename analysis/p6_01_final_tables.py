"""Phase 6/7: final pick tables for the analyst (P19b, P22, P24).

Headline = observed F with rules (win % added per match, regular innings, no-results out), P22b pool
(all countries; IPL retirees excluded).
Beside it: shrunk rank, 90% resampled rank range, top-10 share, how many alternative versions keep the
player in the top 10, opposition-adjusted rank, consistency (D), pressure level (A), total impact (E),
failure rate, clarity markers, bounce-back (bowlers), pace/spin and over-band profiles (batters),
league clutch moments, super-over appearances and public notes.

Inputs come from outputs/review/regular_restricted/ (built by r_02, r_05, r_06 with --decision-pool restricted).
Writes outputs/final/{batters,bowlers}_pick_table.csv and 07_pick_tables.md.
Run: .venv/bin/python analysis/p6_01_final_tables.py
"""
import pandas as pd

from common import OUT, out_dir

SRC = OUT / "review" / "regular_restricted"
# Alternative versions of the score (sensitivity, from r_02's audit). Top-10 count across these.
ALTS = ["raw WPA", "no gentle floor", "no PP floors", "no knockout", "no debut rules", "cap 12", "no cap",
        "per ball", "innings balanced", "shrink F", "IPL or full-member opposition", "team-only events neutral",
        "A-team removed", "shortened innings removed"]
# Public notes (names only searched; 18 Nov 2026). Not exclusions under P22.
NOTES = {"Glenn Maxwell": "skipped IPL 2026 auction (not retired)",
         "Moeen Ali": "skipped IPL 2026 for PSL (not retired from IPL)",
         "Mark Wood": "retired from international cricket Sep 2026 (still eligible: P22 covers IPL retirement only)"}
L: list[str] = []


def say(s=""):
    print(s)
    L.append(str(s))


def build(role):
    sl = pd.read_csv(SRC / f"{role}_shortlist.csv", index_col="pid")
    au = pd.read_csv(SRC / f"{role}_audit.csv", index_col="pid")
    op = pd.read_csv(SRC / f"{role}_opposition.csv", index_col="pid")
    t = pd.DataFrame(index=sl.index)
    t["rank"] = sl["rank"].astype(int)
    t["name"] = sl.name
    t["country"] = sl.country
    t["F"] = sl.F.round(2)
    t["matches"] = sl.matches.astype(int)
    t["vs_IPL_or_full_members"] = sl.strong_matches.astype(int)
    t["shrunk_rank"] = au["shrink F"].rank(ascending=False).reindex(t.index).astype(int)
    t["rank_range_90"] = sl.rank_p05.round().astype(int).astype(str) + "-" + sl.rank_p95.round().astype(int).astype(str)
    t["top10_in_resamples_%"] = sl.top10_pct.round(0)
    alt = au[ALTS].rank(ascending=False).reindex(t.index)
    t["top10_in_alt_versions"] = (alt <= 10).sum(axis=1).astype(str) + f"/{len(ALTS)}"
    t["assoc_adjusted_rank"] = op.illustrative_adjusted_F.rank(ascending=False).reindex(t.index).astype(int)
    oa = pd.read_csv(OUT / "final" / f"opponent_adjusted_{role}.csv", index_col=0)   # from p6_06 (P26)
    t["opp_strength_faced"] = oa.opp_strength_faced.reindex(t.index).round(2)
    t["opp_model_rank"] = oa.rank_adj_main.reindex(t.index)
    t["consistency_D_%"] = sl.consistency_pct.round(0)
    t["pressure_level_A"] = sl.A.round(1)
    t["total_impact_E"] = sl.E.round(0)
    t["failure_rate_%"] = sl.failure_pct.round(0)
    if role == "batters":
        t["risky_shot_shift"] = sl["B1 risky-shot choice"].round(1)
        pr = pd.read_csv(SRC / "batters_profiles.csv")
        pv = pr.pivot_table(index="pid", columns="level", values="pressure_runs_above_expected_per100")
        for c, n in [("Pace", "vs_pace"), ("Spin", "vs_spin"), ("11–15", "overs_11_15"), ("16–20", "overs_16_20")]:
            t[n] = pv[c].reindex(t.index).round(1) if c in pv else None
    else:
        t["full_toss_change"] = sl["W2 full tosses"].round(1)
        t["wides_noballs_change"] = sl["W1 wides + no-balls"].round(1)
        t["bounce_back"] = sl.bounce.round(1)
        bb = pd.read_csv(OUT / "final" / "bowlers_bounce_score.csv", index_col="pid")   # from p6_02 (P14b)
        t["rank_with_10%_bounce"] = bb.rank_10.reindex(t.index)
        t["rank_with_20%_bounce"] = bb.rank_20.reindex(t.index)
    rc = pd.read_csv(OUT / "final" / f"recency_{role}.csv", index_col="pid")   # from p6_04
    t["rank_time_weighted"] = rc["rank_time-weighted (half-life 2y)"].reindex(t.index)
    t["rank_2025_26"] = rc["rank_2025-26"].reindex(t.index)
    t["league_clutch_moments"] = sl.league_clutch_moments
    so = pd.read_csv(OUT / "review" / f"{role}_super_overs.csv")
    so_id = "striker_id" if role == "batters" else "bowler_id"
    t["super_over_apps"] = so.groupby(so_id).match_id.nunique().reindex(t.index).fillna(0).astype(int)
    flags = []
    for pid, r in t.iterrows():
        f = []
        if r.matches < 20:
            f.append("small sample")
        if r.shrunk_rank - r["rank"] >= 15:
            f.append(f"drops to {r.shrunk_rank} when shrunk")
        if r.vs_IPL_or_full_members < 0.6 * r.matches:
            f.append("mostly associate opposition")
        if r["rank"] - r.shrunk_rank >= 10:
            f.append(f"rises to {r.shrunk_rank} when shrunk")
        if pd.isna(r.rank_2025_26):
            f.append("under 8 matches in 2025-26")
        if r.rank_time_weighted - r["rank"] >= 15:
            f.append(f"drops to {int(r.rank_time_weighted)} when recent matches count more")
        if r["name"] in NOTES:
            f.append(NOTES[r["name"]])
        flags.append("; ".join(f))
    t["flags"] = flags
    # 'rank' stays the observed-F-only rank for both roles.
    # P28: bowlers ranked by 90% z(shrunk F) + 10% z(bounce-back) (p6_07).
    if role == "bowlers":
        fs = pd.read_csv(OUT / "final" / "bowlers_final_score.csv", index_col="pid")
        t["shrunk_F_used_in_final"] = fs.shrunk_F.reindex(t.index).round(2)
        t["rank_observed_F_10%_bounce"] = fs.rank_observed_90_10.reindex(t.index)
        t.insert(0, "final_rank", fs.final_rank.reindex(t.index))
    else:   # P29: batters ranked on half-shrunk F over the last 4 years (p6_09)
        fs = pd.read_csv(OUT / "final" / "batters_final_score.csv", index_col="pid")
        t["F_last_4y"] = fs.F_4y.reindex(t.index).round(2)
        t["matches_last_4y"] = fs.matches_4y.reindex(t.index)
        t["half_shrunk_F_last_4y_used_in_final"] = fs.half_shrunk_F_4y.reindex(t.index).round(2)
        t.insert(0, "final_rank", fs.final_rank.reindex(t.index))
    return t.sort_values("final_rank")


def main():
    out = out_dir("final")
    say("# Final pick tables (P22b pool: all countries, IPL retirees out; F with rules, no-results and super overs out of F)\n")
    say("Read across: rank by observed F; shrunk rank and 90% range show how sure we are; "
        "'top10_in_alt_versions' = in how many of 14 alternative rule/score versions the player stays top 10.\n")
    for role in ["batters", "bowlers"]:
        t = build(role)
        t.to_csv(out / f"{role}_pick_table.csv")
        cols = ["final_rank", "rank", "name", "F", "matches", "shrunk_rank", "rank_range_90", "top10_in_resamples_%",
                "top10_in_alt_versions", "opp_model_rank", "consistency_D_%", "flags"]
        say(f"## {role.capitalize()} ({len(t)} shortlisted)\n```\n" + t.head(25)[cols].to_string(index=False) + "\n```")
    (out / "07_pick_tables.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
