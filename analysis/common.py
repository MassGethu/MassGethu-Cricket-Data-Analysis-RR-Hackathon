"""Shared helpers: paths and CSV loading for every analysis script.

All scripts read the supplied CSVs from the project root (read-only) and write to outputs/.

Data version switch (decision P6b): set the environment variable RR_DATA
  RR_DATA=supplied  (default) supplied data only        -> outputs/<phase>/
  RR_DATA=combined  supplied + external T20 leagues      -> outputs/combined/<phase>/
External-data folders (outputs/external/...) are shared by both versions.
"""
import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
MODE = os.environ.get("RR_DATA", "supplied")
assert MODE in ("supplied", "combined"), f"RR_DATA must be 'supplied' or 'combined', not {MODE!r}"
LEAGUES = OUT / "external" / "leagues"
SUPPLIED_CTYPES = ["IPL", "T20I", "A-team"]

FILES = {
    "competitions": "competitions.csv",
    "teams": "teams.csv",
    "matches": "matches.csv",
    "playing_eleven": "playing_eleven.csv",
    "mapping": "competition_team_player_mapping.csv",
    "balls": "ball_by_ball.csv",
}


def load(name: str) -> pd.DataFrame:
    """Load one supplied CSV by short name. IDs stay numeric; flags are parsed later."""
    return pd.read_csv(ROOT / FILES[name], low_memory=False)


def _leagues(name: str) -> pd.DataFrame:
    f = LEAGUES / f"{name}.csv"
    if not f.exists():
        raise FileNotFoundError(f"{f} missing: run analysis/x3_external_leagues.py")
    return pd.read_csv(f, low_memory=False)


def load_balls(include_external: bool = True, include_leagues: bool | None = None) -> pd.DataFrame:
    """Supplied ball_by_ball.csv plus (optionally) the external super-over rows (exception E2) and, in the
    combined version, the external league balls (P6b).

    Every row gets a `source` column: 'supplied' or 'external', so any result can be re-run
    without the external rows (sensitivity check). Requires analysis/x2_super_overs_external.py.
    """
    if include_leagues is None:
        include_leagues = MODE == "combined"
    b = load("balls").assign(source="supplied")
    ext = OUT / "external" / "super_overs_external.csv"
    if include_external:
        if not ext.exists():
            raise FileNotFoundError(f"{ext} missing: run analysis/x1_link_cricsheet.py then x2_super_overs_external.py")
        e = pd.read_csv(ext)
        b = pd.concat([b, e], ignore_index=True)
    if include_leagues:
        b = pd.concat([b, _leagues("balls")], ignore_index=True)
    return b


def load_all() -> dict[str, pd.DataFrame]:
    """Supplied tables. In the combined version, matches and competitions also include the external leagues
    (competitions then carry a `ctype` column for the league). Balls here are always supplied only."""
    d = {k: load(k) for k in FILES}
    if MODE == "combined":
        d["matches"] = pd.concat([d["matches"], _leagues("matches")], ignore_index=True)
        d["competitions"] = pd.concat([d["competitions"], _leagues("competitions")], ignore_index=True)
    return d


def player_names() -> pd.Series:
    """player_id -> name, from the supplied mapping plus (combined version) external league players."""
    pm = load("mapping").drop_duplicates("player_id").set_index("player_id").player_name
    if MODE == "combined":
        ext = _leagues("players").drop_duplicates("player_id").set_index("player_id").name
        pm = pd.concat([pm, ext[~ext.index.isin(pm.index)]])
    return pm


def phase_path(phase: str) -> Path:
    """Folder for a phase's outputs in the current data version (no folder is created)."""
    if MODE == "supplied" or phase.startswith("external"):
        return OUT / phase
    return OUT / "combined" / phase


def out_dir(phase: str) -> Path:
    d = phase_path(phase)
    d.mkdir(parents=True, exist_ok=True)
    return d
