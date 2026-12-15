"""Phase 1, step 2: check how the files link together.

For every foreign key we test (a) orphans: IDs in the child file that are missing from
the parent, and (b) fan-out: whether a join would multiply rows because the parent key
is not unique. Writes outputs/phase1/02_joins.md.

Run: .venv/bin/python analysis/p1_02_joins.py
"""
import pandas as pd

from common import load_all, out_dir

L: list[str] = []


def say(s=""):
    print(s)
    L.append(s)


def check(child, ckey, parent, pkey, label):
    """Orphan + fan-out test for child[ckey] -> parent[pkey]."""
    c = child[ckey].dropna().drop_duplicates()
    p = parent[pkey].drop_duplicates()
    m = c.merge(p, left_on=ckey, right_on=pkey, how="left", indicator=True)
    orphans = (m["_merge"] == "left_only").sum()
    parent_dups = parent.duplicated(subset=pkey).sum()
    joined = len(child.merge(parent[pkey].drop_duplicates() if parent_dups else parent[pkey],
                             left_on=ckey, right_on=pkey, how="left"))
    fan = len(child.merge(parent[pkey], left_on=ckey, right_on=pkey, how="left")) - len(child)
    flag = "OK" if orphans == 0 and fan == 0 else "CHECK"
    say(f"| {label} | {len(c):,} | {orphans:,} | {parent_dups:,} | {fan:,} | {flag} |")
    return m[m["_merge"] == "left_only"][ckey]


def main():
    d = load_all()
    b, m, pe, mp, t, c = d["balls"], d["matches"], d["playing_eleven"], d["mapping"], d["teams"], d["competitions"]

    say("# Phase 1 — join checks\n")
    say("| link (child -> parent) | distinct child keys | orphans | parent dup keys | extra rows on join (fan-out) | status |")
    say("|---|---|---|---|---|---|")
    check(m, ["comp_id"], c, ["comp_id"], "matches.comp_id -> competitions")
    check(t, ["comp_id"], c, ["comp_id"], "teams.comp_id -> competitions")
    check(mp, ["comp_id"], c, ["comp_id"], "mapping.comp_id -> competitions")
    for side in ["home", "away"]:
        mm = m.rename(columns={f"{side}_team_id": "team_id"})
        check(mm, ["comp_id", "team_id"], t, ["comp_id", "team_id"], f"matches.({side}_team_id, comp) -> teams")
    no_ball_matches = check(m, ["match_id"], b, ["match_id"], "matches.match_id found in ball_by_ball?")
    check(b, ["match_id"], m, ["match_id"], "ball_by_ball.match_id -> matches")
    check(pe, ["match_id"], m, ["match_id"], "playing_eleven.match_id -> matches")

    # Players: ball-by-ball people should be in that match's playing XI, and in the mapping for that comp.
    bm = b.merge(m[["match_id", "comp_id"]], on="match_id")
    for role in ["striker", "non_striker", "bowler"]:
        x = bm[["match_id", f"{role}_id"]].rename(columns={f"{role}_id": "player_id"})
        check(x, ["match_id", "player_id"], pe, ["match_id", "player_id"], f"ball.{role} -> playing_eleven (match, player)")
    for role, team in [("striker", "batting_team_id"), ("bowler", "bowling_team_id")]:
        x = bm[["comp_id", team, f"{role}_id"]].rename(columns={team: "team_id", f"{role}_id": "player_id"})
        check(x, ["comp_id", "team_id", "player_id"], mp, ["comp_id", "team_id", "player_id"],
              f"ball.{role} -> mapping (comp, team, player)")
    pem = pe.merge(m[["match_id", "comp_id"]], on="match_id")
    check(pem, ["comp_id", "team_id", "player_id"], mp, ["comp_id", "team_id", "player_id"],
          "playing_eleven -> mapping (comp, team, player)")

    say("\n## Matches with no ball-by-ball rows")
    nb = m[m.match_id.isin(no_ball_matches["match_id"])]
    say(nb["result"].value_counts().to_string())

    say("\n## playing_eleven duplicate (match, team, player) rows")
    dups = pe[pe.duplicated(subset=["match_id", "team_id", "player_id"], keep=False)].sort_values(
        ["match_id", "player_id"])
    say(f"{len(dups)} rows across {dups.match_id.nunique()} matches; is_played split: "
        f"{dups.is_played.value_counts().to_dict()}")
    say(dups.head(8).to_string(index=False))

    say("\nResults of matches with duplicate XI rows (expect super overs -> second batting order):")
    say(m[m.match_id.isin(dups.match_id)][["match_id", "result"]].to_string(index=False))

    say("\n## Ball-by-ball players missing from that match's playing_eleven")
    k = pe[["match_id", "player_id"]].drop_duplicates()
    for role in ["striker", "non_striker", "bowler"]:
        x = b[["match_id", f"{role}_id", f"{role}_name"]].drop_duplicates().merge(
            k, left_on=["match_id", f"{role}_id"], right_on=["match_id", "player_id"], how="left")
        say(f"{role}: {x[x.player_id.isna()][['match_id', f'{role}_id', f'{role}_name']].values.tolist()}")
    say("\n## playing_eleven rows missing from mapping")
    pemm = pem.merge(mp, how="left", on=["comp_id", "team_id", "player_id"])
    say(pemm[pemm.player_name.isna()][["match_id", "comp_id", "team_id", "player_id"]].to_string(index=False))

    say("\n## Player-name consistency (one id -> one name?)")
    names = pd.concat([
        b[["striker_id", "striker_name"]].set_axis(["player_id", "name"], axis=1),
        b[["non_striker_id", "non_striker_name"]].set_axis(["player_id", "name"], axis=1),
        b[["bowler_id", "bowler_name"]].set_axis(["player_id", "name"], axis=1),
        mp[["player_id", "player_name"]].set_axis(["player_id", "name"], axis=1),
    ]).drop_duplicates()
    multi = names.groupby("player_id")["name"].nunique()
    say(f"ids with >1 spelling: {(multi > 1).sum()}")
    say(names[names.player_id.isin(multi[multi > 1].index)].sort_values("player_id").to_string(index=False))
    same = names.groupby("name")["player_id"].nunique()
    say(f"\nnames shared by >1 id (different people, same name?): {(same > 1).sum()}")
    say(names[names.name.isin(same[same > 1].index)].sort_values("name").to_string(index=False))

    (out_dir("phase1") / "02_joins.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
