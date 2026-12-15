"""Phase 7a: combined shortlist (analyst rule 2026-11-18, P25): main-list top 30 + watch-list top 12, per role.

Main list: outputs/final/{role}_pick_table.csv ordered by final_rank (batters F with rules; bowlers 90% F + 10%
bounce-back). Watch-list: outputs/final/watch_{role}.csv, watch-only players with 10+ matches (P25b) (group == 'watch'; the
'main+watch' emerging players with 250+ balls are already ranked in the main list), ordered by the same score.
Both parts keep the uncertainty columns so the final picks can weigh small samples.

Writes outputs/final/shortlist_{batters,bowlers}.csv and 11_shortlist.md.
Run: .venv/bin/python analysis/p6_05_shortlist.py
"""
import pandas as pd

from common import OUT, out_dir

N_MAIN, N_WATCH, MIN_WATCH_MATCHES = 30, 12, 10   # P25b: watch-list players need 10+ matches
L: list[str] = []


def say(s=""):
    print(s)
    L.append(str(s))


def main():
    out = out_dir("final")
    av = pd.read_csv(OUT / "phase5" / "availability.csv").drop_duplicates("pid").set_index("pid")
    say("# Combined shortlist: main top 30 + watch-list top 12\n")
    for role in ["batters", "bowlers"]:
        m = pd.read_csv(out / f"{role}_pick_table.csv", index_col="pid").sort_values("final_rank").head(N_MAIN)
        mm = pd.DataFrame({"part": "Main (250+ balls)", "part_rank": m.final_rank, "name": m.name, "country": m.country,
                           "label": "", "matches": m.matches, "F": m.F, "shrunk_rank": m.shrunk_rank,
                           "rank_range_90": m.rank_range_90, "recent_rank": m.rank_time_weighted,
                           "opp_model_rank": m.opp_model_rank, "opp_strength_faced": m.opp_strength_faced, "flags": m["flags"].fillna("")})
        w = pd.read_csv(out / f"watch_{role}.csv", index_col="pid")
        w = w[(w.group == "watch") & (w.matches >= MIN_WATCH_MATCHES)].sort_values("score", ascending=False).head(N_WATCH)
        ww = pd.DataFrame({"part": "Watch-list (100-249 balls)", "part_rank": range(1, len(w) + 1), "name": w.name,
                           "country": av.country.reindex(w.index), "label": w.label, "matches": w.matches, "F": w.F,
                           "shrunk_rank": w.half_shrunk_rank, "rank_range_90": w.rank_range_90, "recent_rank": None,
                           "opp_model_rank": None, "opp_strength_faced": None, "flags": ""}, index=w.index)
        ww["flags"] = [("; ".join(x for x in [f"only {r.matches} matches" if r.matches < 10 else "",
                                              "no IPL balls" if w.loc[i, "ipl_share_%"] == 0 else ""] if x))
                       for i, r in ww.iterrows()]
        t = pd.concat([mm, ww])
        t.to_csv(out / f"shortlist_{role}.csv")
        cols = ["part_rank", "name", "country", "label", "matches", "F", "shrunk_rank", "rank_range_90", "recent_rank", "flags"]
        say(f"## {role.capitalize()}: main top {N_MAIN}\n```\n" + mm[cols[:2] + cols[2:3] + cols[4:]].to_string(index=False) + "\n```")
        say(f"## {role.capitalize()}: watch-list top {N_WATCH}\n```\n" + ww[cols].to_string(index=False) + "\n```\n")
    (out / "11_shortlist.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
