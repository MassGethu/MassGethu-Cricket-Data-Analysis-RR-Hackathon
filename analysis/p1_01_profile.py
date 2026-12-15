"""Phase 1, step 1: profile every supplied CSV.

For each file: rows, columns, dtype, null count/%, distinct values, examples,
full-row duplicates, and candidate primary-key uniqueness.
Writes outputs/phase1/01_profile.md (and prints it).

Run: .venv/bin/python analysis/p1_01_profile.py
"""
import pandas as pd

from common import load_all, out_dir

# What we believe one row is, and the key that should be unique if so.
GRAIN = {
    "competitions": ("one competition (a series / tournament season)", ["comp_id"]),
    "teams": ("one team taking part in one competition", ["comp_id", "team_id"]),
    "matches": ("one match", ["match_id"]),
    "playing_eleven": ("one player in one team's squad for one match", ["match_id", "team_id", "player_id"]),
    "mapping": ("one player registered to one team in one competition", ["comp_id", "team_id", "player_id"]),
    "balls": ("one delivery (legal or illegal)", ["match_id", "innings", "innings_ball_num"]),
}


def profile(name: str, df: pd.DataFrame) -> str:
    grain, key = GRAIN[name]
    lines = [f"## {name}", f"- rows: {len(df):,}  |  columns: {df.shape[1]}",
             f"- one row = {grain}",
             f"- full-row duplicates: {df.duplicated().sum():,}"]
    dup_key = df.duplicated(subset=key).sum()
    lines.append(f"- duplicates on key {key}: {dup_key:,}" + ("  <-- NOT UNIQUE" if dup_key else "  (unique)"))
    lines += ["", "| column | dtype | nulls | null % | distinct | examples / range |", "|---|---|---|---|---|---|"]
    for c in df.columns:
        s = df[c]
        n = s.isna().sum()
        if pd.api.types.is_numeric_dtype(s) and s.nunique() > 12:
            ex = f"min {s.min()} / median {s.median()} / max {s.max()}"
        else:
            vc = s.value_counts(dropna=True).head(5)
            ex = "; ".join(f"{k} ({v:,})" for k, v in vc.items())
        lines.append(f"| {c} | {s.dtype} | {n:,} | {n / len(df):.1%} | {s.nunique():,} | {str(ex)[:110]} |")
    return "\n".join(lines) + "\n"


def main():
    dfs = load_all()
    report = "# Phase 1 — file profiles\n\n" + "\n".join(profile(k, v) for k, v in dfs.items())
    path = out_dir("phase1") / "01_profile.md"
    path.write_text(report)
    print(report)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
