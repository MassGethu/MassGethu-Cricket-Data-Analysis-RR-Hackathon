"""Phase 5f: "pressure affects clarity, not skill". Can we see a player's decision-making under pressure,
and is it a repeatable trait (which would qualify the 'clutch is mostly luck' finding)?

High-pressure ball = pressure weight >= 1.5 (side-specific); normal = below 1.5. Main lists after P22.

Clarity markers (each ball gets: marker - expected marker for the same situation, where the situation cell
is phase x innings x wickets-in-hand band x required-rate band, pooled over all balls; wicket markers use the Phase 4 exp_out):
 Batters
  B1 risky-shot choice: share of premeditated / high-risk strokes (slog, slog sweep, scoops, reverse
     sweep, switch, upper cut, pick-up, hook, inside-out, paddle sweep) among balls faced with a stroke.
  B2 risky-shot execution: out on a risky stroke, per risky stroke.
  B3 run-out involvement: run out (either end) per ball at the crease.
  B4 dismissal after dots: out on the ball right after 2+ consecutive dots faced, minus expected.
  B5 dismissal type: share of dismissals that are 'self-inflicted' (caught off a risky stroke, run out,
     stumped) vs 'beaten' (bowled, LBW, caught off a normal stroke).
 Bowlers
  W1 wides and no-balls per ball.
  W2 full tosses per legal ball (classic execution error).
Tests per marker
  (a) does pressure change it for players in general?  mean residual on high-pressure minus normal balls.
  (b) is a player's own change repeatable?  200 random match splits, Spearman-Brown (like T2).
  (c) does it relate to the ranking score F?  rank correlation of a player's pressure-minus-normal with F.

Writes outputs/phase5/06_clarity.md and clarity_{batters,bowlers}.csv.
Run: .venv/bin/python analysis/p5_06_clarity.py
"""
import numpy as np
import pandas as pd

import p5_03_wpa_rules as p3
from common import OUT, ROOT, load, out_dir

HP, N_SPLIT, SEED, MIN_HP = 1.5, 200, 3, 60
MIN_N = {"B2": 15, "B4": 15, "B5": 5}   # high-pressure chances needed per player (rarer events need fewer)
RISKY = {"Slog", "Slog Sweep", "Paddle Scoop", "Reverse Sweep", "Reverse Paddle Scoop", "Switch", "UpperCut",
         "PickUp", "Paddle Sweep", "Hook Shot", "Inside out"}
KEYS = ["match_id", "innings", "innings_ball_num"]
L: list[str] = []


def say(s=""):
    print(s)
    L.append(str(s))


def balls():
    s = pd.read_csv(OUT / "phase2" / "match_state.csv", low_memory=False,
                    usecols=KEYS + ["phase", "wkts_in_hand", "rrr", "striker_id", "non_striker_id", "bowler_id", "faced",
                                    "legal", "use_bat", "use_bowl", "state_ok", "is_wicket", "dismissal_type",
                                    "dismissed_player_id", "extras_type", "dot"])
    b = pd.read_csv(ROOT / "ball_by_ball.csv", low_memory=False, usecols=KEYS + ["stroke", "delivery_style"])
    v = pd.read_csv(OUT / "phase4" / "ball_values.csv", usecols=KEYS + ["exp_out", "pw_bat", "pw_bowl"])
    pw = pd.read_csv(OUT / "phase3" / "pressure_weights.csv", usecols=KEYS + ["usable"])
    s = s.merge(b, on=KEYS, how="left").merge(v, on=KEYS, how="left").merge(pw, on=KEYS, how="left")
    s = s[s.usable.fillna(False) & s.innings.isin([1, 2])].copy()
    # situation cell: phase x innings x wickets band x required-rate band (chases), so that risk forced by the
    # match situation (e.g. needing 12 an over) is not mistaken for lost clarity
    rrr = pd.cut(s.rrr, [-np.inf, 6, 8, 10, 12, 15, np.inf]).astype(str).where(s.innings == 2, "1st")
    s["cell"] = (s.phase.astype(str) + "|" + s.innings.astype(str) + "|"
                 + pd.cut(s.wkts_in_hand, [-1, 3, 6, 10]).astype(str) + "|" + rrr)
    s["risky"] = s.stroke.isin(RISKY)
    s["out_striker"] = s.is_wicket.fillna(False) & (s.dismissed_player_id == s.striker_id)
    return s


def resid(d, col, mask=None):
    """marker minus the situation-cell average (cells pooled over all players and pressure levels)."""
    d = d if mask is None else d[mask]
    return d.assign(r=d[col].astype(float) - d.groupby("cell")[col].transform("mean"))


def batter_markers(s, ids):
    f = s[s.faced & s.use_bat & s.striker_id.isin(ids)].copy()
    f["pid"], f["hp"] = f.striker_id, f.pw_bat >= HP
    out = {}
    out["B1 risky-shot choice"] = resid(f, "risky", f.stroke.notna())
    out["B2 risky-shot execution"] = resid(f, "out_striker", f.risky)
    # run-outs at either end
    ro = s[s.use_bat].melt(id_vars=KEYS + ["cell", "pw_bat", "is_wicket", "dismissal_type", "dismissed_player_id"],
                           value_vars=["striker_id", "non_striker_id"], value_name="pid")
    ro = ro[ro.pid.isin(ids)]
    ro["runout"] = ro.is_wicket.fillna(False) & ro.dismissal_type.eq("RunOut") & (ro.dismissed_player_id == ro.pid)
    ro["hp"] = ro.pw_bat >= HP
    out["B3 run-out involvement"] = resid(ro, "runout")
    # out right after 2+ dots faced
    f = f.sort_values(KEYS)
    f["dot_i"] = f["dot"].fillna(0).astype(int)
    prev = f.groupby(["pid", "match_id"]).dot_i.transform(lambda x: x.shift(1, fill_value=0) + x.shift(2, fill_value=0))
    a = f[prev >= 2].copy()
    a["r"] = a.out_striker.astype(float) - a.exp_out
    out["B4 out after 2+ dots"] = a
    # dismissal type: self-inflicted share among dismissals (striker dismissals + run-outs)
    w = s[s.is_wicket.fillna(False) & s.use_bat & s.dismissed_player_id.isin(ids)].copy()
    w["pid"] = w.dismissed_player_id
    w["hp"] = w.pw_bat >= HP
    w["self"] = w.dismissal_type.isin(["RunOut", "Stump"]) | (w.dismissal_type.eq("Caught") & w.risky)
    out["B5 self-inflicted dismissal share"] = resid(w, "self")
    return out


def bowler_markers(s, ids):
    f = s[s.use_bowl & s.bowler_id.isin(ids)].copy()
    f["pid"], f["hp"] = f.bowler_id, f.pw_bowl >= HP
    f["wd_nb"] = f.extras_type.isin(["wide", "Overstep"])
    f["full_toss"] = f.delivery_style.eq("Full Toss")
    return {"W1 wides + no-balls": resid(f, "wd_nb"), "W2 full tosses": resid(f, "full_toss", f.legal.astype(bool))}


def player_change(d):
    """per player: mean residual on high-pressure balls minus on normal balls."""
    t = d.groupby(["pid", "hp"]).r.agg(["mean", "size"]).unstack("hp")
    t = t.reindex(columns=pd.MultiIndex.from_product([["mean", "size"], [False, True]]))
    t.columns = [f"{a}_{'hp' if b else 'norm'}" for a, b in t.columns]
    t = t.dropna()
    return t.assign(change=t.mean_hp - t.mean_norm)


def split_rel(d, rng):
    m = d.match_id.unique()
    rs = []
    for _ in range(N_SPLIT):
        half = set(rng.choice(m, len(m) // 2, replace=False))
        x = d.match_id.isin(half)
        a, b = player_change(d[x]), player_change(d[~x])
        j = a.index.intersection(b.index)
        r = a.change[j].corr(b.change[j], method="spearman")
        rs.append(2 * r / (1 + r))
    return np.nanmean(rs), np.nanquantile(rs, .05), np.nanquantile(rs, .95)


def main():
    s = balls()
    sp = p3.balls()
    avail = pd.read_csv(OUT / "phase5" / "availability.csv")
    names = load("mapping").drop_duplicates("player_id").set_index("player_id").player_name
    rng = np.random.default_rng(SEED)
    say("# Clarity under pressure\n")
    for side, f, fn in [("bat", "main_batters", batter_markers), ("bowl", "main_bowlers", bowler_markers)]:
        ex = set(avail[(avail.list == f) & avail.exclude.notna()].pid)
        ids = pd.read_csv(OUT / "phase5" / f"{f}.csv", index_col=0).index
        ids = ids[~ids.isin(ex)]
        F = p3.per_player(p3.per_match(sp, side)).F_rules
        rows, cols = {}, {}
        for name, d in fn(s, ids).items():
            pop = d[d.hp].r.mean() - d[~d.hp].r.mean()
            mm = d.groupby(["match_id", "hp"]).r.agg(["sum", "size"]).unstack("hp", fill_value=0).to_numpy()
            boot = []
            for _ in range(200):   # match-level bootstrap for the general pressure effect
                x = mm[rng.integers(0, len(mm), len(mm))].sum(0)   # columns: sum F, sum T, size F, size T
                boot.append(x[1] / x[3] - x[0] / x[2])
            lo, hi = np.quantile(boot, [.05, .95])
            t = player_change(d)
            t = t[t.size_hp >= MIN_N.get(name[:2], MIN_HP)]
            d = d[d.pid.isin(t.index)]
            rel = split_rel(d, rng)
            rows[name] = {"pressure effect (pts per 100)": round(100 * pop, 2),
                          "effect 90% range": f"{100 * lo:.2f} to {100 * hi:.2f}",
                          "players": len(t), "repeatability": round(rel[0], 2),
                          "5-95% range": f"{rel[1]:.2f} to {rel[2]:.2f}",
                          "link to F": round(t.change.corr(F.reindex(t.index), method="spearman"), 2)}
            cols[name] = 100 * t.change
        say(f"## {f.split('_')[1].capitalize()} ({len(ids)} players)\n```\n" + pd.DataFrame(rows).T.to_string() + "\n```")
        c = pd.DataFrame(cols)
        c.insert(0, "name", c.index.map(names))
        c.round(2).to_csv(out_dir("phase5") / f"clarity_{f.split('_')[1]}.csv")
    say("\npressure effect: how much the marker changes on high-pressure balls for players in general, after "
        "allowing for phase, innings and wickets (points per 100 balls / chances). repeatability: does a player's "
        "OWN change show up again in the other half of matches (0 = luck). link to F: does a bigger change go with "
        "a lower/higher ranking score.")
    (out_dir("phase5") / "06_clarity.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
