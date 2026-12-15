"""Phase 4: how much each ball's outcome was worth above what was expected, and each player's ratings.

Plain-language idea
  * Expected outcome: for each ball, the runs and the chance of a wicket an average player would produce in
    that exact situation (balls left, wickets in hand, required rate, competition, season). T3, T12.
  * Ball value in runs = (runs - expected runs) - wicket cost x (out - chance of out).
    Wicket cost = runs the batting side is expected to lose by losing a wicket at that point (T13).
    Batter value is from the batter's side; bowler value is the same thing from the bowler's side.
  * Per player (per 100 balls):
      normal   = average value on all their balls (their usual level)
      pressure = pressure-weighted average value (weights from Phase 3b)
      delta    = pressure - normal  (better or worse than their own usual level under pressure)
    Bowlers also get bounce-back = value on the rest of an over after conceding a boundary, minus normal.

Scope: IPL + T20I balls, plus A-team balls for "new" players (P1/P1b). No-result matches and 48610's chase
have no pressure weight; they still count towards a player's normal level (P3, P9).
Reads outputs/phase2/match_state.csv and outputs/phase3/pressure_weights.csv.
Writes outputs/phase4/ball_values.csv, batters.csv, bowlers.csv, 01_player_value.md.
Run: .venv/bin/python analysis/p4_01_player_value.py
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import log_loss, mean_poisson_deviance
from sklearn.model_selection import GroupKFold

from common import MODE, OUT, SUPPLIED_CTYPES, out_dir, phase_path, player_names

SEED = 7
KEYS = ["match_id", "innings", "innings_ball_num"]
FEATS = ["inn", "balls_left", "wkts_in_hand", "rrr_f", "ctype_code", "year"]
CAPS = {"no cap": None, "cap 99.9th pct": .999, "cap 99.5th pct": .995}
CAP = 15                       # P15
SHOW_MIN_BALLS = 500           # display only; eligibility is decided separately (P5)
L: list[str] = []


def say(s=""):
    s = str(s)
    print(s)
    L.append(s)


def load():
    s = pd.read_csv(phase_path("phase2") / "match_state.csv", low_memory=False)
    w = pd.read_csv(phase_path("phase3") / "pressure_weights.csv")
    s = s.merge(w[KEYS + ["li", "pw_bat", "pw_bowl", "usable"]], on=KEYS, how="left")
    s = s.sort_values(["match_date", "match_id", "innings", "innings_ball_num"]).reset_index(drop=True)
    s["inn"] = np.where(s.innings == 1, 1, 2)
    s["rrr_f"] = s.rrr.clip(0, 36).fillna(-1)
    order = SUPPLIED_CTYPES + sorted(set(s.ctype.dropna()) - set(SUPPLIED_CTYPES))   # leagues in combined version
    s["ctype_code"] = s.ctype.map({c: i for i, c in enumerate(order)})
    s["is_supplied"] = s.ctype.isin(SUPPLIED_CTYPES)
    s["year"] = s.match_date.str[:4].astype(int)
    s["out"] = (s.is_wicket & (s.dismissed_player_id == s.striker_id)).astype(int)   # striker dismissed
    return s


def reg(mono=None, loss="squared_error"):
    return HistGradientBoostingRegressor(loss=loss, max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                         min_samples_leaf=500, l2_regularization=5.0, monotonic_cst=mono,
                                         categorical_features=[FEATS.index("ctype_code")], random_state=SEED)


def clf():
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                          min_samples_leaf=500, l2_regularization=5.0,
                                          categorical_features=[FEATS.index("ctype_code")], random_state=SEED)


def check_and_fit(name, model_fn, X, y, groups, kind):
    """Out-of-sample check (5 folds grouped by match) against the 'same over number' baseline used earlier."""
    p = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, groups):
        m = model_fn().fit(X.iloc[tr], y[tr])
        p[te] = m.predict_proba(X.iloc[te])[:, 1] if kind == "clf" else m.predict(X.iloc[te])
    return model_fn().fit(X, y), p


def runs_to_come_table():
    """Expected runs still to come, ER[b, w], from the Phase 3 backwards pass (first innings, T13).
    Smooth and always higher with more wickets or more balls left."""
    import p3_02_win_probability as wpm
    d = wpm.load()
    wp = wpm.WP(d[d.train])
    return wp.R @ np.arange(wp.R.shape[2])


def wicket_value(s, ER):
    """Runs a batting side expects to lose by losing a wicket on this ball: ER(b-1, w) - ER(b-1, w-1)."""
    b = np.clip(s.balls_left.values - 1, 0, 120).astype(int)
    w = np.clip(s.wkts_in_hand.values, 1, 10).astype(int)
    return np.maximum(ER[b, w] - ER[b, w - 1], 0)


def player_table(s, pid, val, pw, use, extra=None):
    d = s[use].assign(v=val[use], w=pw[use])
    d["w"] = d.w.fillna(0)
    g = d.groupby(pid)
    t = pd.DataFrame({
        "balls": g.size(),
        "matches": g.match_id.nunique(),
        "pressure_exposure": g.w.sum(),                         # sum of pressure weights ("effective balls")
        "high_pressure_balls": g.w.apply(lambda x: int((x >= 1.5).sum())),
        "normal_x100": 100 * g.v.mean(),
    })
    wsum = d.assign(wv=d.w * d.v).groupby(pid).wv.sum()
    t["pressure_x100"] = 100 * wsum / t.pressure_exposure.where(t.pressure_exposure > 0)
    t["delta_x100"] = t.pressure_x100 - t.normal_x100
    for name, q in CAPS.items():
        if q is None:
            continue
        cap = s.loc[s.usable.fillna(False), pw.name].quantile(q)
        wc = d.w.clip(upper=cap)
        t[f"pressure_x100_{name}"] = 100 * (wc * d.v).groupby(d[pid]).sum() / wc.groupby(d[pid]).sum()
    # P15 decided: pressure weights capped at 15 -> the ratings used for ranking
    wc = d.w.clip(upper=CAP)
    t["pressure_x100_cap15"] = 100 * (wc * d.v).groupby(d[pid]).sum() / wc.groupby(d[pid]).sum()
    t["delta_x100_cap15"] = t.pressure_x100_cap15 - t.normal_x100
    if extra is not None:
        t = t.join(extra)
    return t


# ---------- league carry-over factors (P18, combined version only) ----------
DATA_DRIVEN = ["CPL", "PSL", "BPL", "ILT20", "MLC", "Blast", "SA20", "LPL", "BBL"]
TIER = {"SMAT": 0.4, "SuperSmash": 0.4, "CSAT20": 0.4, "IrelandIP": 0.4, "NPL": 0.4}
MIN_SHARED_BALLS = 100


def carryover(d, pid, league, rng):
    """How much of a player's edge in `league` shows up in IPL/T20I (T19).
    Uses players with 100+ balls in both. Slope of IPL/T20I value on league value, corrected for the
    noise in each player's league average (otherwise luck would make every league look weaker)."""
    m = d[d.ctype.isin(["IPL", "T20I"])].groupby(pid).v.agg(mean_m="mean", n_m="size")
    lg = d[d.ctype == league].groupby(pid).v.agg(mean_l="mean", n_l="size", var_l="var")
    j = m.join(lg, how="inner")
    j = j[(j.n_m >= MIN_SHARED_BALLS) & (j.n_l >= MIN_SHARED_BALLS)]

    def est(x):
        true_var = x.mean_l.var() - (x.var_l / x.n_l).mean()
        return np.cov(x.mean_m, x.mean_l)[0, 1] / true_var if true_var > 0 else np.nan

    if len(j) < 5:
        return len(j), np.nan, (np.nan, np.nan)
    boot = [est(j.sample(len(j), replace=True, random_state=int(rng.integers(1e9)))) for _ in range(500)]
    return len(j), est(j), tuple(np.nanpercentile(boot, [5, 95]))


def league_factors(s, use_bat, use_bowl):
    rng = np.random.default_rng(SEED)
    rows = []
    sides = {"bat": (s[use_bat & (s.striker_id > 0)].assign(v=s.val_bat), "striker_id"),
             "bowl": (s[use_bowl & (s.bowler_id > 0)].assign(v=s.val_bowl), "bowler_id")}
    for lg in DATA_DRIVEN + list(TIER):
        row = {"league": lg}
        for side, (d, pid) in sides.items():
            n, f, (lo, hi) = carryover(d, pid, lg, rng)
            row.update({f"shared_{side}": n, f"estimate_{side}": f, f"ci90_low_{side}": lo, f"ci90_high_{side}": hi})
            if lg in TIER or np.isnan(f):
                row[f"factor_{side}"] = TIER.get(lg, 0.4)
                row[f"source_{side}"] = "tier"
            else:
                row[f"factor_{side}"] = float(np.clip(f, 0.1, 1.0))
                row[f"source_{side}"] = "data"
        rows.append(row)
    return pd.DataFrame(rows).set_index("league")


def main():
    s = load()
    say("# Phase 4: value above expected and player ratings\n")

    # ---------- expected outcomes ----------
    fit_rows = s.usable.fillna(False) | s.no_result      # all real balls (not 48610 chase)
    bat = s[fit_rows & s.faced]
    bowl = s[fit_rows]
    say("## 1. Expected-outcome models (out-of-sample, 5 folds grouped by match)\n")
    rows = []
    m_runs, p_runs = check_and_fit("bat runs", lambda: reg(loss="poisson"), bat[FEATS], bat.runs.values, bat.match_id, "reg")
    m_out, p_out = check_and_fit("striker out", clf, bat[FEATS], bat.out.values, bat.match_id, "clf")
    m_conc, p_conc = check_and_fit("conceded", lambda: reg(loss="poisson"), bowl[FEATS], bowl.conceded.values, bowl.match_id, "reg")
    m_bw, p_bw = check_and_fit("bowler wicket", clf, bowl[FEATS], bowl.bowler_wkt.values, bowl.match_id, "clf")
    # baseline used in the early pressure test: average for the same innings + over number
    for subset in ["all balls", "supplied balls only"]:
      for name, y, p, df, kind in [("batter runs", bat.runs.values, p_runs, bat, "reg"), ("striker out", bat.out.values, p_out, bat, "clf"),
                                 ("runs conceded", bowl.conceded.values, p_conc, bowl, "reg"), ("bowler wicket", bowl.bowler_wkt.values, p_bw, bowl, "clf")]:
        base = df.assign(y=y).groupby(["innings", "overid"]).y.transform("mean").clip(1e-4, None).values
        k = df.is_supplied.values if subset == "supplied balls only" else np.ones(len(y), bool)
        y, p, base = y[k], p[k], base[k]
        if kind == "reg":
            rows.append({"subset": subset, "outcome": name, "model": mean_poisson_deviance(y, np.clip(p, 1e-4, None)),
                         "same-over average": mean_poisson_deviance(y, base), "metric": "Poisson deviance", "n": len(y)})
        else:
            rows.append({"subset": subset, "outcome": name, "model": log_loss(y, p, labels=[0, 1]),
                         "same-over average": log_loss(y, base.clip(1e-4, 1 - 1e-4), labels=[0, 1]), "metric": "log loss", "n": len(y)})
    say("Lower is better. The model should beat the simple 'same over number' average used earlier:\n```\n"
        + pd.DataFrame(rows).round(4).to_string(index=False) + "\n```")
    pd.DataFrame(rows).to_csv(out_dir("phase4") / "expected_model_cv.csv", index=False)

    s["exp_runs"] = m_runs.predict(s[FEATS])
    s["exp_out"] = m_out.predict_proba(s[FEATS])[:, 1]
    s["exp_conc"] = m_conc.predict(s[FEATS])
    s["exp_bwkt"] = m_bw.predict_proba(s[FEATS])[:, 1]
    ER = runs_to_come_table()
    s["wkt_value"] = wicket_value(s, ER)
    say("\nWicket cost in runs (runs a team expects to lose by losing a wicket now), from the Phase 3 model:")
    bl, wk = [114, 84, 60, 30, 12, 6], [10, 7, 4, 2, 1]
    tab = pd.DataFrame([[ER[b - 1, w] - ER[b - 1, w - 1] for w in wk] for b in bl], index=pd.Index(bl, name="balls_left"),
                       columns=pd.Index(wk, name="wkts_in_hand"))
    say("```\n" + tab.round(1).to_string() + "\n```")

    # ---------- ball values ----------
    s["val_bat"] = np.where(s.faced, (s.runs - s.exp_runs) - s.wkt_value * (s.out - s.exp_out), np.nan)
    s["val_bowl"] = -(s.conceded - s.exp_conc) + s.wkt_value * (s.bowler_wkt - s.exp_bwkt)
    say("\nAverage ball value (should be close to 0 by construction): "
        f"batting {s.val_bat.mean():.4f}, bowling {s.val_bowl.mean():.4f} runs per ball.")

    # ---------- bounce-back (P14) ----------
    bd = (s.is_four | s.is_six) & s.faced
    g = s.groupby(["match_id", "innings", "overid", "bowler_id"])
    s["after_boundary_in_over"] = (g[[]].cumcount() >= 0) & ((bd.groupby([s.match_id, s.innings, s.overid, s.bowler_id]).cumsum() - bd) > 0)

    # ---------- player tables ----------
    use_bat = s.faced & s.use_bat & (s.usable.fillna(False) | s.no_result)
    use_bowl = s.use_bowl & (s.usable.fillna(False) | s.no_result)
    if MODE == "combined":
        lf = league_factors(s, use_bat, use_bowl)
        lf.to_csv(out_dir("phase4") / "league_weights.csv")
        say("\n## League carry-over factors (P18, T19)\n")
        say("How much of a player's edge in each league shows up in IPL/T20I (1.0 = counts fully). "
            "League ball values are multiplied by this factor. 'data' = estimated from players with 100+ balls "
            "in both; 'tier' = fixed 0.4 (too few shared players). 90% range from 500 bootstrap resamples.")
        say("```\n" + lf.round(2).to_string() + "\n```")
        s["val_bat_raw"], s["val_bowl_raw"] = s.val_bat, s.val_bowl
        s["val_bat"] = s.val_bat * s.ctype.map(lf.factor_bat).fillna(1.0)
        s["val_bowl"] = s.val_bowl * s.ctype.map(lf.factor_bowl).fillna(1.0)
    bb = s[use_bowl & s.after_boundary_in_over].groupby("bowler_id").agg(bounce_balls=("val_bowl", "size"),
                                                                           bounce_x100=("val_bowl", lambda x: 100 * x.mean()))
    batters = player_table(s, "striker_id", s.val_bat, s.pw_bat, use_bat)
    bowlers = player_table(s, "bowler_id", s.val_bowl, s.pw_bowl, use_bowl, extra=bb)
    bowlers["bounce_delta_x100"] = bowlers.bounce_x100 - bowlers.normal_x100

    nm = player_names()
    for t in (batters, bowlers):
        t.insert(0, "name", t.index.map(nm))

    # traditional stats for intuition
    bs = s[use_bat].groupby("striker_id").agg(runs=("runs", "sum"), outs=("out", "sum"))
    batters["strike_rate"] = 100 * bs.runs / batters.balls
    batters["average"] = bs.runs / bs.outs.replace(0, np.nan)
    ws = s[use_bowl].groupby("bowler_id").agg(conc=("conceded", "sum"), legal=("legal", "sum"), wk=("bowler_wkt", "sum"))
    bowlers["economy"] = 6 * ws.conc / ws.legal
    bowlers["wickets"] = ws.wk

    out = out_dir("phase4")
    s[KEYS + ["striker_id", "bowler_id", "exp_runs", "exp_out", "exp_conc", "exp_bwkt", "wkt_value", "val_bat",
              "val_bowl", "pw_bat", "pw_bowl", "after_boundary_in_over"]].to_csv(out / "ball_values.csv", index=False)
    batters.to_csv(out / "batters.csv")
    bowlers.to_csv(out / "bowlers.csv")

    # ---------- what it looks like ----------
    for label, t, cols in [("Batters", batters, ["name", "balls", "pressure_exposure", "strike_rate", "normal_x100",
                                                 "pressure_x100", "delta_x100"]),
                           ("Bowlers", bowlers, ["name", "balls", "pressure_exposure", "economy", "normal_x100",
                                                 "pressure_x100", "delta_x100", "bounce_balls", "bounce_delta_x100"])]:
        e = t[t.balls >= SHOW_MIN_BALLS]
        say(f"\n## {label} with {SHOW_MIN_BALLS}+ balls ({len(e)} players; display only, eligibility is P5)\n")
        say("Values are runs above expected per 100 balls. normal = usual level, pressure = pressure-weighted level, "
            "delta = pressure minus normal.")
        say(f"Correlation between normal and pressure level: {e.normal_x100.corr(e.pressure_x100):.2f}; "
            f"between normal and delta: {e.normal_x100.corr(e.delta_x100):.2f}.")
        say(f"Top 12 by pressure level:\n```\n{e.nlargest(12, 'pressure_x100')[cols].round(1).to_string()}\n```")
        say(f"Top 12 by delta (best vs own normal):\n```\n{e.nlargest(12, 'delta_x100')[cols].round(1).to_string()}\n```")
        rk = e[[c for c in e.columns if c.startswith("pressure_x100")]].rank(ascending=False)
        say("Effect of capping extreme weights (P15): rank correlation with no cap, and biggest rank moves:")
        for c in rk.columns[1:]:
            mv = (rk[c] - rk["pressure_x100"]).abs()
            say(f"- {c.replace('pressure_x100_', '')}: Spearman {rk['pressure_x100'].corr(rk[c], method='spearman'):.3f}; "
                f"largest move {int(mv.max())} places ({e.loc[mv.idxmax(), 'name']}); players moving 10+ places: {int((mv >= 10).sum())}")

    say("\n## Eligibility (P5): how many players at each threshold\n")
    rows = []
    for t, label in [(batters, "batters"), (bowlers, "bowlers")]:
        for nb in [250, 500, 750, 1000]:
            for pe in [0, 150, 300]:
                rows.append({"who": label, "min balls": nb, "min pressure exposure": pe,
                             "players": int(((t.balls >= nb) & (t.pressure_exposure >= pe)).sum())})
    say("```\n" + pd.DataFrame(rows).pivot_table(index=["who", "min balls"], columns="min pressure exposure",
                                                 values="players").to_string() + "\n```")
    say("Pressure exposure = sum of a player's pressure weights, i.e. how many 'average-pressure balls' they faced/bowled.")
    (out / "01_player_value.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
