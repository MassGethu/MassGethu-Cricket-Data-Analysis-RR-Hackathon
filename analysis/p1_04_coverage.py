"""Phase 1, step 4+5: coverage by competition type and season, knockouts, and how many
batters/bowlers clear different ball-count thresholds.

Competition type: IPL (comp_name starts 'IPL'), T20I (match_format == 'T20I'),
Other (non-IPL 'T20' competitions, i.e. A-team / emerging tournaments).
Legal ball = not a wide and not a no-ball ('Overstep' or 'other').
Balls faced = legal balls + no-balls (a no-ball counts as a ball faced for the batter; wides do not).
Balls bowled = legal balls only (super overs excluded).

Writes outputs/phase1/04_coverage.md and outputs/phase1/player_ball_counts.csv.
Run: .venv/bin/python analysis/p1_04_coverage.py
"""
import pandas as pd

from common import load_all, out_dir

L: list[str] = []
NO_BALLS = ["Overstep", "other"]


def say(s=""):
    s = str(s)
    print(s)
    L.append(s)


def comp_type(c: pd.DataFrame) -> pd.Series:
    t = pd.Series("Other", index=c.index)
    t[c.match_format == "T20I"] = "T20I"
    t[c.comp_name.str.startswith("IPL")] = "IPL"
    return t


def main():
    d = load_all()
    b, m, c = d["balls"], d["matches"], d["competitions"].copy()
    c["ctype"] = comp_type(c)
    m = m.merge(c[["comp_id", "comp_name", "ctype"]], on="comp_id")
    m["year"] = m.match_date.str[:4]
    b = b[b.innings <= 2].merge(m[["match_id", "ctype", "year", "knock_out"]], on="match_id")
    b["legal"] = ~b.extras_type.isin(["wide"] + NO_BALLS)
    b["faced"] = b.extras_type.ne("wide")  # NaN != 'wide' -> True

    say("# Phase 1 — coverage and eligibility\n")
    say("## Competitions by type")
    say(c.ctype.value_counts().to_string())
    say("Non-IPL, non-T20I competitions: " + "; ".join(c[c.ctype == "Other"].comp_name))

    say("\n## Matches and legal balls by type and year (year = match_date)")
    mt = m.pivot_table(index="year", columns="ctype", values="match_id", aggfunc="count", fill_value=0, margins=True)
    bt = b[b.legal].pivot_table(index="year", columns="ctype", values="match_id", aggfunc="count", fill_value=0,
                                margins=True)
    say("Matches:\n```\n" + mt.to_string() + "\n```")
    say("Legal balls (innings 1–2):\n```\n" + bt.to_string() + "\n```")

    say("\n## Stages and knockouts")
    say("```\n" + pd.crosstab(m.stage, [m.ctype, m.knock_out]).to_string() + "\n```")
    say("Knockout matches by type: " + str(m[m.knock_out == 1].ctype.value_counts().to_dict()))
    say("T20I 'Others' stage = bilateral series games (no league/knockout structure).")

    say("\n## T20I teams (associates vs full members)")
    tm = pd.concat([m[m.ctype == "T20I"].home_team, m[m.ctype == "T20I"].away_team]).value_counts()
    say("```\n" + tm.to_string() + "\n```")

    # Player ball counts
    bat = b[b.faced].groupby(["striker_id", "ctype"]).size().unstack(fill_value=0)
    bowl = b[b.legal].groupby(["bowler_id", "ctype"]).size().unstack(fill_value=0)
    for x in (bat, bowl):
        x["All"] = x.sum(axis=1)
    names = pd.concat([b[["striker_id", "striker_name"]].set_axis(["pid", "name"], axis=1),
                       b[["bowler_id", "bowler_name"]].set_axis(["pid", "name"], axis=1)]).drop_duplicates("pid")
    names = names.set_index("pid")["name"]

    say("\n## How many players clear each threshold?")
    rows = []
    for thr in [100, 250, 500, 1000]:
        r = {"threshold (balls)": thr}
        for col in ["All", "IPL", "T20I"]:
            r[f"batters {col}"] = int((bat.get(col, 0) >= thr).sum())
            r[f"bowlers {col}"] = int((bowl.get(col, 0) >= thr).sum())
        rows.append(r)
    say("```\n" + pd.DataFrame(rows).to_string(index=False) + "\n```")
    say(f"Total distinct batters: {len(bat)}, bowlers: {len(bowl)}")
    say("\nBalls-faced distribution among batters: " + str(bat["All"].describe(percentiles=[.5, .75, .9]).round(0).to_dict()))
    say("Balls-bowled distribution among bowlers: " + str(bowl["All"].describe(percentiles=[.5, .75, .9]).round(0).to_dict()))
    say("\nTop 10 by balls faced:\n```\n" + bat.sort_values("All", ascending=False).head(10).rename(index=names).to_string() + "\n```")
    say("Top 10 by balls bowled:\n```\n" + bowl.sort_values("All", ascending=False).head(10).rename(index=names).to_string() + "\n```")

    out = out_dir("phase1")
    bat.add_prefix("faced_").join(bowl.add_prefix("bowled_"), how="outer").fillna(0).astype(int).rename_axis(
        "player_id").assign(name=lambda x: x.index.map(names)).to_csv(out / "player_ball_counts.csv")
    (out / "04_coverage.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
