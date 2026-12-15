"""Phase 5: reliable ratings and draft rankings (supplied data).

Plain-language idea
  * Shrinkage (empirical Bayes): a player's measured level = true skill + luck. With few balls, luck is big,
    so we pull the number towards the average in proportion to how noisy it is. The noise of each number is
    measured by resampling the player's matches (bootstrap, 500 times).
  * Confidence ranges: the same resampling gives a 90% range for each score and for each player's rank.
  * Consistency: share of a player's high-pressure matches in which they were above expected, and a
    split-half check of how much the pressure rating reflects skill rather than luck.

Score (P16, P14b): z(pressure level) + z(delta) for batters; bowlers 80% of that + 20% z(bounce-back).
All values use pressure weights capped at 15 (P15), shrunk numbers, z-scores over the main-list pool.
Groups (P5b, P17): main list = 250+ balls and played in 2025/26 (normal shrinkage); watch-list = 100–249 balls
and played in 2025/26, or debut 2024+ with 250+ balls (half-strength shrinkage). League clutch moments (P18c)
= league matches since 18 Nov 2023 with top-1% win probability added; evidence only, not in the score.

Reads outputs/phase2, phase4 (supplied) and outputs/combined/phase2, phase3 (league clutch moments),
outputs/external/debuts.csv. Writes outputs/phase5/*.csv and 01_ratings.md.
Run: .venv/bin/python analysis/p5_01_ratings.py
"""
import numpy as np
import pandas as pd

from common import OUT, SUPPLIED_CTYPES, load, out_dir

SEED, REPS, CAP = 7, 500, 15
MAIN_MIN, WATCH_MIN, ACTIVE_FROM, EMERGING_FROM = 250, 100, "2025-01-01", "2024-01-01"
BOUNCE_W = 0.2
CLUTCH_FROM = "2023-11-18"
L: list[str] = []


def say(s=""):
    s = str(s)
    print(s)
    L.append(s)


def load_balls():
    s = pd.read_csv(OUT / "phase2" / "match_state.csv", low_memory=False,
                    usecols=["match_id", "innings", "innings_ball_num", "ctype", "match_date", "faced", "use_bat",
                             "use_bowl", "no_result", "state_ok"])
    v = pd.read_csv(OUT / "phase4" / "ball_values.csv")
    w = pd.read_csv(OUT / "phase3" / "pressure_weights.csv", usecols=["match_id", "innings", "innings_ball_num", "usable"])
    s = s.merge(v, on=["match_id", "innings", "innings_ball_num"]).merge(w, on=["match_id", "innings", "innings_ball_num"])
    s["real"] = s.usable.fillna(False) | s.no_result
    return s


def player_match(s, side):
    """Per player-match sums, the unit we resample (matches, not balls, so streaky matches count once)."""
    if side == "bat":
        d = s[s.faced & s.use_bat & s.real].assign(pid=s.striker_id, v=s.val_bat, w=s.pw_bat)
    else:
        d = s[s.use_bowl & s.real].assign(pid=s.bowler_id, v=s.val_bowl, w=s.pw_bowl)
    d = d.assign(w=d.w.fillna(0).clip(upper=CAP), ipl=(d.ctype == "IPL").astype(int))
    d["wv"] = d.w * d.v
    d["vb"] = np.where(d.after_boundary_in_over, d.v, 0.0)
    d["nb"] = d.after_boundary_in_over.astype(int)
    g = d.groupby(["pid", "match_id"]).agg(n=("v", "size"), sv=("v", "sum"), sw=("w", "sum"), swv=("wv", "sum"),
                                           nb=("nb", "sum"), svb=("vb", "sum"), ipl=("ipl", "sum"),
                                           date=("match_date", "first")).reset_index()
    return g


def stats(g, k=None):
    """Player-level numbers from (optionally reweighted) player-match rows."""
    k = np.ones(len(g)) if k is None else k
    a = pd.DataFrame({c: g[c].to_numpy() * k for c in ["n", "sv", "sw", "swv", "nb", "svb"]}, index=g.index)
    a["pid"] = g.pid.to_numpy()
    t = a.groupby("pid").sum()
    out = pd.DataFrame(index=t.index)
    out["normal"] = 100 * t.sv / t.n
    out["pressure"] = 100 * t.swv / t.sw.where(t.sw > 0)
    out["delta"] = out.pressure - out.normal
    out["bounce"] = 100 * t.svb / t.nb.where(t.nb > 0) - out.normal
    return out


def bootstrap(g):
    rng = np.random.default_rng(SEED)
    reps = [stats(g, rng.poisson(1.0, len(g))) for _ in range(REPS)]
    return reps


def shrink(x, se, pool, strength):
    """Empirical Bayes: true-skill spread tau^2 = spread of measured values minus average noise (pool only)."""
    mu = x[pool].mean()
    tau2 = max(x[pool].var() - (se[pool] ** 2).mean(), 1e-6)
    b = tau2 / (tau2 + se ** 2)                       # 1 = trust fully, 0 = all luck
    b = 1 - (1 - b) * strength                        # half strength for the watch-list (P5b)
    return mu + b * (x - mu), b, mu, tau2


def league_clutch():
    """P18c: league matches since CLUTCH_FROM where the player's win probability added is top-1%."""
    c = OUT / "combined"
    s = pd.read_csv(c / "phase2" / "match_state.csv", low_memory=False,
                    usecols=["match_id", "innings", "innings_ball_num", "ctype", "match_date", "striker_id", "bowler_id", "faced"])
    w = pd.read_csv(c / "phase3" / "wp_leverage.csv", usecols=["match_id", "innings", "innings_ball_num", "wpa"])
    s = s.merge(w, on=["match_id", "innings", "innings_ball_num"])
    lg = s[~s.ctype.isin(SUPPLIED_CTYPES) & (s.match_date >= CLUTCH_FROM) & s.wpa.notna()]
    out = {}
    for side, x in [("bat", lg[lg.faced].groupby(["striker_id", "match_id"]).wpa.sum()),
                    ("bowl", (-lg.wpa).groupby([lg.bowler_id, lg.match_id]).sum())]:
        thr = x.quantile(.99)
        out[side] = (x[x >= thr].groupby(level=0).size(), thr)
    return out


def build(side, g, debut, names, clutch):
    pt = stats(g)
    reps = bootstrap(g)
    info = g.groupby("pid").agg(balls=("n", "sum"), matches=("match_id", "nunique"), ipl_balls=("ipl", "sum"),
                                last=("date", "max"), pressure_exposure=("sw", "sum"), bounce_balls=("nb", "sum"))
    t = info.join(pt)
    t["ipl_share_%"] = 100 * t.ipl_balls / t.balls
    t["debut"] = pd.to_datetime(t.index.map(debut))
    t["active"] = t["last"] >= ACTIVE_FROM
    t["emerging"] = t.debut >= EMERGING_FROM
    t = t[t.index > 0]
    main = (t.balls >= MAIN_MIN) & t.active
    watch = t.active & ((t.balls.between(WATCH_MIN, MAIN_MIN - 1)) | (t.emerging & (t.balls >= MAIN_MIN)))
    t["group"] = np.select([main & watch, main, watch], ["main+watch", "main", "watch"], "")
    t["label"] = np.where(t.emerging, "Emerging", np.where(t.balls < MAIN_MIN, "Limited-chance veteran", ""))
    t = t[t.group != ""].copy()
    strength = np.where(t.group == "watch", 0.5, 1.0)
    pool = t.group.str.startswith("main")
    rep_frames = {m: pd.concat([r[m] for r in reps], axis=1).reindex(t.index) for m in ["normal", "pressure", "delta", "bounce"]}
    shr = {}
    for m in ["normal", "pressure", "delta", "bounce"]:
        if side == "bat" and m == "bounce":
            continue
        se = rep_frames[m].std(axis=1)
        t[f"{m}_se"] = se
        t[f"{m}_s"], t[f"{m}_trust"], mu, tau2 = shrink(t[m], se, pool, strength)
        shr[m] = (mu, t[f"{m}_trust"])
        say(f"- {side} {m}: average {mu:.1f}, true-skill spread (sd) {np.sqrt(tau2):.1f}, typical noise (sd) "
            f"{se[pool].median():.1f} per 100 balls; median trust {t.loc[pool, f'{m}_trust'].median():.2f} (main list)")
    zp = lambda x, ref: (x - ref.mean()) / ref.std()
    ref_p, ref_d = t.loc[pool, "pressure_s"], t.loc[pool, "delta_s"]
    t["score"] = zp(t.pressure_s, ref_p) + zp(t.delta_s, ref_d)
    if side == "bowl":
        ref_b = t.loc[pool, "bounce_s"]
        t["score"] = (1 - BOUNCE_W) * t.score + BOUNCE_W * zp(t.bounce_s.fillna(ref_b.mean()), ref_b)
    # rank ranges: rescore every bootstrap replicate with the same shrinkage and scaling
    sc = []
    for i in range(REPS):
        r = {m: shr[m][0] + shr[m][1] * (rep_frames[m].iloc[:, i] - shr[m][0]) for m in shr}
        s_i = zp(r["pressure"], ref_p) + zp(r["delta"], ref_d)
        if side == "bowl":
            s_i = (1 - BOUNCE_W) * s_i + BOUNCE_W * zp(r["bounce"].fillna(ref_b.mean()), ref_b)
        sc.append(s_i)
    sc = pd.concat(sc, axis=1)
    for grp, mask in [("main", pool), ("watch", t.group.str.endswith("watch"))]:
        rk = sc[mask].rank(ascending=False)
        t.loc[mask, f"{grp}_rank"] = t.loc[mask, "score"].rank(ascending=False, method="first")
        t.loc[mask, f"{grp}_rank_p5"] = rk.quantile(.05, axis=1)
        t.loc[mask, f"{grp}_rank_p95"] = rk.quantile(.95, axis=1)
    t["score_p5"], t["score_p95"] = sc.quantile(.05, axis=1), sc.quantile(.95, axis=1)
    # consistency: matches with real pressure (pressure weight sum >= 10) where the player beat expected
    gm = g[g.pid.isin(t.index) & (g.sw >= 10)]
    t["pressure_matches"] = gm.groupby("pid").size().reindex(t.index).fillna(0).astype(int)
    t["pressure_match_win_%"] = 100 * (gm.swv > 0).groupby(gm.pid).mean().reindex(t.index)
    cnt, _ = clutch[side]
    t["league_clutch_moments"] = cnt.reindex(t.index).fillna(0).astype(int)
    t.insert(0, "name", t.index.map(names))
    return t


def split_half(g, pool_ids):
    """Reliability: correlate each player's pressure level in odd vs even matches (main-list players)."""
    g = g[g.pid.isin(pool_ids)].sort_values(["pid", "date"])
    g["half"] = g.groupby("pid").cumcount() % 2
    a = {h: stats(g[g.half == h].reset_index(drop=True)) for h in [0, 1]}
    r = {m: a[0][m].corr(a[1][m]) for m in ["normal", "pressure", "delta"]}
    return {m: (v, 2 * v / (1 + v)) for m, v in r.items()}   # Spearman-Brown for full length


def main():
    s = load_balls()
    names = load("mapping").drop_duplicates("player_id").set_index("player_id").player_name
    deb = pd.read_csv(OUT / "external" / "debuts.csv")
    deb["cd"] = pd.to_datetime(deb[["t20i_debut_cs", "ipl_debut_cs"]].min(axis=1))
    first = pd.concat([s.groupby("striker_id").match_date.min(), s.groupby("bowler_id").match_date.min()]).groupby(level=0).min()
    debut = deb.set_index("player_id").cd.combine_first(pd.to_datetime(first))
    clutch = league_clutch()
    out = out_dir("phase5")
    say("# Phase 5: reliable ratings (supplied data)\n")
    say(f"League clutch-moment thresholds (top 1% of league player-matches since {CLUTCH_FROM}): "
        f"batting {clutch['bat'][1]:.2f}, bowling {clutch['bowl'][1]:.2f} win probability added.\n")
    say("## Shrinkage summary\n")
    res = {}
    for side in ["bat", "bowl"]:
        g = player_match(s, side)
        t = build(side, g, debut, names, clutch)
        res[side] = (t, g)
    say("\n## Reliability (split-half: odd vs even matches, main-list players)\n")
    say("r = how similar a player's two halves are; full-length reliability (Spearman-Brown) in brackets. "
        "1 = all skill, 0 = all luck.")
    for side, (t, g) in res.items():
        r = split_half(g, t.index[t.group.str.startswith("main")])
        say(f"- {side}: " + "; ".join(f"{m} r={v[0]:.2f} ({v[1]:.2f})" for m, v in r.items()))

    show_b = ["name", "label", "balls", "ipl_share_%", "pressure_s", "delta_s", "score", "score_p5", "score_p95",
              "pressure_match_win_%", "pressure_matches", "league_clutch_moments"]
    for side, (t, _) in res.items():
        cols = show_b + (["bounce_s"] if side == "bowl" else [])
        nm = "batters" if side == "bat" else "bowlers"
        mm = t[t.group.str.startswith("main")].sort_values("main_rank")
        ww = t[t.group.str.endswith("watch")].sort_values("watch_rank")
        mm.to_csv(out / f"main_{nm}.csv")
        ww.to_csv(out / f"watch_{nm}.csv")
        say(f"\n## Main list, {nm}: {len(mm)} players (250+ balls, active 2025/26)\n")
        say("Values are runs above expected per 100 balls after shrinkage. rank range = 90% range over 500 resamples.")
        x = mm.head(25).assign(rank_range=lambda d: d.main_rank_p5.astype(int).astype(str) + "–" + d.main_rank_p95.astype(int).astype(str))
        say("```\n" + x[["main_rank", "rank_range"] + cols].round(1).to_string() + "\n```")
        say(f"\n## Watch-list, {nm}: {len(ww)} players\n")
        x = ww.head(15).assign(rank_range=lambda d: d.watch_rank_p5.astype(int).astype(str) + "–" + d.watch_rank_p95.astype(int).astype(str))
        say("```\n" + x[["watch_rank", "rank_range"] + cols].round(1).to_string() + "\n```")
    (out / "01_ratings.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
