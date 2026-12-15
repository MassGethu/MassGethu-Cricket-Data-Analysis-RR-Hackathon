"""Phase 9a: figures and computed facts for the methodology PDF.

Reads only existing outputs (and, for three aggregates, the shared helpers that built them):
  - pressure share of F, average pressure weight by over x wickets, and the shrinkage trust curve are computed
    here with p5_03_wpa_rules / p6_10_old_vs_new helpers (same balls and formulas as the final scores);
  - everything else is read from outputs/*.csv or parsed from the phase reports (outputs/*/*.md).
Writes outputs/report/fig/*.png and outputs/report/facts.json (numbers the PDF text quotes).
Run: .venv/bin/python analysis/p9_01_report_figures.py
"""
import json
import re

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

import p5_03_wpa_rules as p3  # noqa: E402
import p6_10_old_vs_new as p610  # noqa: E402
from common import OUT, out_dir  # noqa: E402

FIG = out_dir("report") / "fig"
FIG.mkdir(parents=True, exist_ok=True)
INK, MUTED, GRID = "#1f2933", "#6b7280", "#e5e7eb"
C = {"blue": "#2563eb", "orange": "#e07b00", "green": "#16834a", "red": "#c2410c", "purple": "#7c3aed",
     "grey": "#9ca3af", "teal": "#0f766e", "pink": "#be185d"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.titleweight": "bold", "axes.titlesize": 10,
                     "axes.titlelocation": "left", "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight"})
FACTS: dict = {}
P31_BAT = ["Vaibhav Sooryavanshi", "Ashutosh Sharma", "Virat Kohli", "Heinrich Klaasen", "Shreyas Iyer",
           "Abhishek Sharma", "Sai Sudharsan", "Phil Salt", "Suryakumar Yadav", "Tim David"]
P31_BOWL = ["Rashid Khan", "Sunil Narine", "Mujeeb Ur Rahman", "Jasprit Bumrah", "Axar Patel", "Kuldeep Yadav",
            "Nathan Ellis", "Josh Hazlewood", "Varun Chakravarthy", "Abrar Ahmed"]


def save(fig, name):
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)


def md_block(path, after):
    """Return the lines of the first ``` block that follows the line containing `after` in a markdown report."""
    lines = (OUT / path).read_text().split("\n")
    i = next(k for k, l in enumerate(lines) if after in l)
    j = next(k for k in range(i + 1, len(lines)) if lines[k].startswith("```"))
    k = next(k for k in range(j + 1, len(lines)) if lines[k].startswith("```"))
    return lines[j + 1:k]


# ---------------------------------------------------------------- 1 pipeline
def fig_pipeline():
    steps = ["Supplied CSVs\n201,018 balls", "Clean + check\n(Phase 1)", "Match state\nper ball (Ph 2)",
             "Win probability\nmodel (Ph 3)", "Leverage\nper ball", "Pressure weight\n5 rules, cap 15",
             "Win % added\n(WPA) per ball", "F per match\n(Ph 5)", "Shrinkage\n+ bounce-back",
             "Rank + rank\nranges (Ph 6)", "Final checks\nSR / economy", "Top 10s\n(P31)"]
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.set_axis_off()
    ax.set_xlim(0, 6)
    ax.set_ylim(0, 2)
    for i, s in enumerate(steps):
        r, c = divmod(i, 6)
        c = c if r == 0 else 5 - c
        x, y = c + 0.08, 1.15 - r * 1.0
        col = C["blue"] if i < 6 else C["teal"]
        ax.add_patch(FancyBboxPatch((x, y), 0.84, 0.62, boxstyle="round,pad=0.02,rounding_size=0.06",
                                    fc=col, ec="none", alpha=0.12 if i not in (5, 7, 11) else 0.28))
        ax.text(x + 0.42, y + 0.31, s, ha="center", va="center", fontsize=8, color=INK)
        if i < len(steps) - 1:
            if i == 5:
                ax.annotate("", xy=(5.5, 0.77), xytext=(5.5, 1.15), arrowprops=dict(arrowstyle="->", color=MUTED))
            elif r == 0:
                ax.annotate("", xy=(c + 1.08, y + 0.31), xytext=(c + 0.92, y + 0.31), arrowprops=dict(arrowstyle="->", color=MUTED))
            else:
                ax.annotate("", xy=(c - 0.08, y + 0.31), xytext=(c + 0.08, y + 0.31), arrowprops=dict(arrowstyle="->", color=MUTED))
    save(fig, "f01_pipeline")


# ---------------------------------------------------------------- 2 coverage
def fig_coverage(ms):
    m = ms.groupby("match_id").agg(ctype=("ctype", "first"), date=("match_date", "first"))
    m["year"] = m.date.str[:4]
    t = m.groupby(["year", "ctype"]).size().unstack(fill_value=0)[["IPL", "T20I", "A-team"]]
    FACTS["matches_with_balls"] = int(len(m))
    FACTS["matches_by_type"] = {k: int(v) for k, v in t.sum().items()}
    fig, ax = plt.subplots(figsize=(7, 2.8))
    bottom = np.zeros(len(t))
    for col, cc in zip(t.columns, [C["blue"], C["orange"], C["grey"]]):
        ax.bar(t.index, t[col], bottom=bottom, color=cc, label=col, width=0.6)
        bottom += t[col].to_numpy()
    for x, v in zip(t.index, bottom):
        ax.text(x, v + 3, int(v), ha="center", fontsize=8, color=INK)
    ax.set_ylabel("matches with ball-by-ball data")
    ax.set_title("Matches per year: IPL and T20Is, plus two A-team events")
    ax.legend(ncol=3, loc="upper left")
    save(fig, "f02_coverage")


# ---------------------------------------------------------------- 3 candidate situations
def fig_candidates():
    c = pd.read_csv(OUT / "pressure" / "01_candidates.csv")
    pick = {"N1 Chase: required rate >=10, >=6 balls left [bat]": "accepted",
            "N1 Chase: required rate >=10, >=6 balls left [bowl]": "accepted",
            "N2 Close finish: last 30 balls, need 0.8–2 runs/ball [bat]": "accepted",
            "N2 Close finish: last 30 balls, need 0.8–2 runs/ball [bowl]": "accepted",
            "N3 New batter (first 5 balls) after 2+ wkts in last 3 overs [bat]": "accepted",
            "C2 Close 19th over of a live chase [bowl]": "accepted",
            "C10 Knockout match [bat]": "accepted", "C1 TRUE debut, T20I or IPL (Cricsheet dates) [bat]": "accepted",
            "C3 Rest of over after boundary on ball 1–2 [bowl]": "secondary",
            "N5 Ball after conceding a boundary [bowl]": "secondary",
            "C5 After being hit on stock delivery this over [bowl]": "secondary",
            "C7 Scored 50+ last innings [bat]": "rejected", "C7 Took 3+ wkts last match [bowl]": "rejected",
            "C8 Last 3 innings all <15 (spot at risk) [bat]": "rejected", "N4 Batter on 3+ consecutive dots [bat]": "rejected",
            "N6 Captain batting [bat]": "rejected", "C4 Last powerplay over (6th) [bowl]": "rejected",
            "C2 19th over [bowl]": "rejected"}
    d = c[c.situation.isin(pick)].copy()
    d["group"] = d.situation.map(pick)
    d["label"] = d.situation.str.replace(r"\s*\(Cricsheet dates\)", "", regex=True).str.replace(" (first 5 balls)", "", regex=False)
    order = {"accepted": 0, "secondary": 1, "rejected": 2}
    d = d.sort_values(["group", "within_runs_x100"], key=lambda s: s.map(order) if s.name == "group" else s)
    fig, ax = plt.subplots(figsize=(7.4, 5.4))
    cols = d.group.map({"accepted": C["blue"], "secondary": C["orange"], "rejected": C["grey"]})
    ax.barh(range(len(d)), d.within_runs_x100, color=cols)
    ax.set_yticks(range(len(d)), d.label, fontsize=7.2)
    ax.invert_yaxis()
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_xlabel("change vs the same player's own normal (runs per 100 balls; bowlers = runs conceded)")
    ax.set_title("Which situations change how players perform?")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=cc, label=g) for g, cc in [("accepted (pressure)", C["blue"]), ("secondary signal", C["orange"]),
                                                               ("rejected (no effect)", C["grey"])]], loc="lower right", fontsize=7.5)
    save(fig, "f03_candidates")


# ---------------------------------------------------------------- 4 win-prob calibration
def fig_calibration():
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.1), sharey=True)
    for ax, inn, lab in [(axes[0], 1, "Batting first"), (axes[1], 2, "Chasing")]:
        rows = md_block("phase3/01_win_probability.md", f"Calibration of the chosen model, innings {inn}")
        vals = [r.split() for r in rows if r.strip().startswith("(")]
        p = [float(v[3]) for v in vals]   # row: "(0.0, 0.1]  balls  predicted  actual"
        a = [float(v[4]) for v in vals]
        n = [int(v[2]) for v in vals]
        ax.plot([0, 1], [0, 1], color=GRID, lw=1.2, label="perfect")
        ax.scatter(p, a, s=np.sqrt(n) * 1.6, color=C["blue"], alpha=0.8, label="model (dot size = balls)")
        ax.plot(p, a, color=C["blue"], lw=0.8)
        ax.set_title(lab)
        ax.set_xlabel("predicted chance of winning")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("how often that side actually won")
    axes[0].legend(fontsize=7, loc="upper left")
    save(fig, "f04_calibration")
    cv = pd.read_csv(OUT / "phase3" / "wp_cv.csv")
    ch = cv[cv.model.eq("backwards + calibrated (chosen)") & cv.innings.astype(str).isin(["1", "2"])]
    FACTS["wp"] = {str(r.innings): {"log_loss": round(r.log_loss, 4), "brier": round(r.brier, 4), "auc": round(r.auc, 4)}
                   for r in ch.itertuples()}


# ---------------------------------------------------------------- 5/6/7 pressure weights, leverage, share of F
def pressure_figs(s, ms):
    keys = ["match_id", "innings", "innings_ball_num"]
    d = s.merge(ms[keys + ["overid", "wkts_before", "phase"]], on=keys)
    reg = d[d.innings.le(2) & ~d.no_result.fillna(False) & d.usable.fillna(False)]
    # leverage by phase
    t = reg.groupby(["innings", "phase"]).li.agg(["mean", lambda v: v.quantile(.9)]).reset_index()
    t.columns = ["innings", "phase", "mean", "p90"]
    fig, ax = plt.subplots(figsize=(7, 2.8))
    phases = ["powerplay", "middle", "death"]
    w = 0.38
    for k, (inn, col) in enumerate([(1, C["grey"]), (2, C["blue"])]):
        x = np.arange(3) + (k - 0.5) * w
        tt = t[t.innings == inn].set_index("phase").reindex(phases)
        ax.bar(x, tt["mean"], w, color=col, label=f"{'batting first' if inn == 1 else 'chasing'}: average")
        ax.scatter(x, tt["p90"], marker="_", s=260, color=INK, zorder=3)
    ax.scatter([], [], marker="_", s=120, color=INK, label="90th percentile ball")
    ax.axhline(1, color=C["orange"], lw=0.8, ls="--")
    ax.set_xticks(range(3), phases)
    ax.set_ylabel("leverage index (average ball = 1)")
    ax.set_title("Leverage: chases, and especially chase death overs, carry the most at stake")
    ax.legend(fontsize=7.5, loc="upper left")
    save(fig, "f05_leverage")
    # heatmap of average batting pressure weight
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.4), sharey=True)
    vmax = 2.6
    for ax, inn, lab in [(axes[0], 1, "Batting first"), (axes[1], 2, "Chasing")]:
        h = reg[reg.innings == inn].groupby(["wkts_before", "overid"]).pw_bat.agg(["mean", "size"])
        h = h[h["size"] >= 30]["mean"].unstack().reindex(index=range(0, 10), columns=range(1, 21))
        im = ax.imshow(h, aspect="auto", origin="lower", cmap="Blues", vmin=0, vmax=vmax,
                       extent=[0.5, 20.5, -0.5, 9.5])
        ax.set_title(lab)
        ax.set_xlabel("over")
        ax.grid(False)
    axes[0].set_ylabel("wickets down")
    cb = fig.colorbar(im, ax=axes, shrink=0.85)
    cb.set_label("average batting pressure weight")
    save(fig, "f06_heatmap")
    # share of F from high-pressure balls
    out = {}
    for side, faced, pw, boost, sign in [("bat", True, "pw_bat", "boost_bat", 1), ("bowl", False, "pw_bowl", "boost_bowl", -1)]:
        x = reg[(reg.faced & reg.use_bat) if side == "bat" else reg.use_bowl]
        adj = (sign * x.wpa * x[boost]).abs()
        hp = x[pw] >= 1.5
        out[side] = {"balls_%": round(100 * hp.mean(), 1), "abs_F_%": round(100 * adj[hp].sum() / adj.sum(), 1)}
    FACTS["high_pressure_share"] = out
    FACTS["li_share"] = {f"LI>{v}": round(100 * (reg.li > v).mean(), 1) for v in (1, 1.5, 2, 3, 5)}
    fig, ax = plt.subplots(figsize=(6.2, 2.0))
    labels, vals = [], []
    for side, lab in [("bat", "batting"), ("bowl", "bowling")]:
        labels += [f"{lab}: share of balls", f"{lab}: share of F (size of swings)"]
        vals += [out[side]["balls_%"], out[side]["abs_F_%"]]
    cols = [C["grey"], C["blue"], C["grey"], C["teal"]]
    ax.barh(range(4), vals, color=cols)
    for i, v in enumerate(vals):
        ax.text(v + 1, i, f"{v:.0f}%", va="center", fontsize=8)
    ax.set_yticks(range(4), labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_title("High-pressure balls (weight 1.5+) are few, but carry a big share of F")
    save(fig, "f07_share")


# ---------------------------------------------------------------- 8 methods compared
def fig_methods():
    res = {}
    for role, lab in [("Batters", "bat"), ("Bowlers", "bowl")]:
        rows = md_block("phase5/02_ranking_options.md", f"## {role}")
        res[lab] = {r.split()[0]: float(r.split()[-1]) for r in rows[1:] if r.strip()}
    names = {"A_pressure_level": "A pressure level", "B_blend_pressure_normal": "B pressure+normal",
             "C_high_pressure_only": "C high-pressure balls only", "D_consistency_%": "D consistency %",
             "E_total_pressure_impact": "E total impact", "F_wpa_per_match": "F win % added per match",
             "G_failure_rate_%": "G failure rate", "H_combo_A+F": "H A+F", "I_combo_A+D+F": "I A+D+F"}
    FACTS["methods_reliability"] = res
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    keys = list(names)
    y = np.arange(len(keys))
    ax.barh(y - 0.2, [res["bat"][k] for k in keys], 0.38, color=C["blue"], label="batters")
    ax.barh(y + 0.2, [res["bowl"][k] for k in keys], 0.38, color=C["teal"], label="bowlers")
    ax.set_yticks(y, [names[k] for k in keys], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("repeatability (full-length split-half; 1 = all skill, 0 = all luck)")
    ax.set_title("F (win % added per match) is the most repeatable way to rank")
    ax.legend(loc="lower right")
    save(fig, "f08_methods")


# ---------------------------------------------------------------- 9 is clutch real
def fig_delta():
    txt = (OUT / "phase5" / "01_ratings.md").read_text()
    pat = re.compile(r"- (bat|bowl) (normal|pressure|delta|bounce): average [-\d.]+, true-skill spread \(sd\) ([\d.]+), typical noise \(sd\) ([\d.]+).*?median trust ([\d.]+)")
    rows = [(f"{a} {b}", float(c), float(d), float(e)) for a, b, c, d, e in pat.findall(txt)]
    FACTS["shrinkage_summary"] = rows
    fig, ax = plt.subplots(figsize=(7, 3))
    y = np.arange(len(rows))
    ax.barh(y - 0.2, [r[1] for r in rows], 0.38, color=C["blue"], label="true-skill spread between players")
    ax.barh(y + 0.2, [r[2] for r in rows], 0.38, color=C["grey"], label="typical luck (noise)")
    for i, r in enumerate(rows):
        ax.text(max(r[1], r[2]) + 0.3, i, f"trust {r[3]:.2f}", va="center", fontsize=7.5, color=INK)
    ax.set_yticks(y, [r[0].replace("bat", "batting").replace("bowl ", "bowling ") for r in rows], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("runs above expected per 100 balls (standard deviation)")
    ax.set_title("'Better than your own normal under pressure' (delta) has no skill signal")
    ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    save(fig, "f09_delta")


# ---------------------------------------------------------------- 10 clarity
def fig_clarity():
    out = []
    for role in ["Batters", "Bowlers"]:
        rows = md_block("phase5/06_clarity.md", f"## {role}")
        for r in rows[1:]:
            m = re.match(r"(\w\d .+?)\s{2,}(-?[\d.]+)\s+(-?[\d.]+) to (-?[\d.]+)\s+(\d+)\s+(-?[\d.]+)", r)
            if m:
                out.append((m.group(1).strip(), float(m.group(2)), float(m.group(3)), float(m.group(4)), float(m.group(6))))
    FACTS["clarity"] = out
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.9), sharey=True)
    y = np.arange(len(out))
    axes[0].barh(y, [o[1] for o in out], color=C["blue"], xerr=[[o[1] - o[2] for o in out], [o[3] - o[1] for o in out]],
                 error_kw=dict(ecolor=MUTED, lw=0.8))
    axes[0].set_yticks(y, [o[0] for o in out], fontsize=7.5)
    axes[0].invert_yaxis()
    axes[0].axvline(0, color=MUTED, lw=0.8)
    axes[0].set_title("Effect of pressure on everyone")
    axes[0].set_xlabel("change per 100 balls (90% range)")
    axes[1].barh(y, [o[4] for o in out], color=[C["teal"] if o[4] > 0.2 else C["grey"] for o in out])
    axes[1].axvline(0, color=MUTED, lw=0.8)
    axes[1].set_title("Is a player's own change repeatable?")
    axes[1].set_xlabel("repeatability (0 = luck)")
    save(fig, "f10_clarity")


# ---------------------------------------------------------------- 11 reliability tests (T21)
def fig_tests():
    res = {}
    for role, lab in [("Batters", "bat"), ("Bowlers", "bowl")]:
        rows = md_block("phase5/04_reliability_tests.md", f"## {role}")
        res[lab] = {}
        for r in rows[1:]:
            parts = r.rsplit(None, 5)
            if len(parts) == 6:
                res[lab][parts[0].strip()] = [float(v) for v in parts[1:]]
    FACTS["t21"] = res
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.0), sharey=True)
    labs = ["final", "F", "D", "A", "E"]
    for ax, lab, title in [(axes[0], "bat", "Batters"), (axes[1], "bowl", "Bowlers")]:
        tests = list(res[lab])[:4]
        x = np.arange(len(tests))
        for k, (m, cc) in enumerate(zip(labs[1:], [C["blue"], C["orange"], C["grey"], C["teal"]])):
            ax.bar(x + (k - 1.5) * 0.2, [res[lab][t][k + 1] for t in tests], 0.2, color=cc, label=m)
        ax.set_xticks(x, ["odd/even", "random halves", "early vs late", "past->own future"], fontsize=7.5, rotation=15)
        ax.set_title(title)
    axes[0].set_ylabel("repeatability")
    axes[1].legend(title="method", fontsize=7.5)
    save(fig, "f11_tests")


# ---------------------------------------------------------------- 12 shrinkage trust curve
def fig_trust():
    av = pd.read_csv(OUT / "phase5" / "availability.csv")
    curves = {}
    for side, role, strength, window in [("bat", "batters", 0.5, True), ("bowl", "bowlers", 1.0, False)]:
        m = pd.read_csv(OUT / "phase5" / f"main_{role}.csv", index_col=0)
        ex = set(av[(av.list == f"main_{role}") & av.exclude.notna()].pid)
        g = p610.data(side, m.index[~m.index.isin(ex)])
        if window:
            g = g[g.date >= p610.CUT4]
        t = (100 * g.adj).groupby(g.pid).agg(["mean", "var", "count"])
        tau = max(0.0, t["mean"].var() - (t["var"] / t["count"]).mean())
        v = t["var"].median()
        n = np.arange(3, 151)
        trust = tau / (tau + v / n)
        curves[role] = {"tau": round(tau, 3), "median_var": round(v, 2), "n": n, "trust": 1 - strength * (1 - trust)}
    FACTS["trust"] = {k: {"tau": v["tau"], "median_var": v["median_var"],
                          "trust_at_25": round(float(v["trust"][22]), 2), "trust_at_100": round(float(v["trust"][97]), 2)}
                      for k, v in curves.items()}
    fig, ax = plt.subplots(figsize=(6.6, 2.8))
    for role, cc, lab in [("batters", C["blue"], "batters (half strength, last 4 years)"), ("bowlers", C["teal"], "bowlers (full strength, all years)")]:
        ax.plot(curves[role]["n"], curves[role]["trust"], color=cc, lw=2, label=lab)
    ax.set_ylim(0, 1)
    ax.set_xlabel("matches played")
    ax.set_ylabel("share of own F that is trusted")
    ax.set_title("Shrinkage: the more matches, the more a player's own number is trusted")
    ax.legend(fontsize=8, loc="lower right")
    save(fig, "f12_trust")


# ---------------------------------------------------------------- 13 old vs new
def fig_oldnew():
    res = {}
    for role in ["Batters", "Bowlers"]:
        rows = md_block("final/15_old_vs_new.md", f"## {role}")
        res[role] = {}
        for r in rows[1:]:
            m = re.match(r"(.+?)\s{2,}(-?[\d.]+)\s+(-?[\d.]+)", r)
            if m:
                res[role][m.group(1).strip()] = (float(m.group(2)), float(m.group(3)))
    FACTS["t32"] = res
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.0), sharey=True)
    keys = ["T1 player halves", "T2 fixture halves", "T3 early vs late", "T4 2024-01-01 corr", "T4 2024-07-01 corr", "T4 2025-01-01 corr"]
    short = ["player\nhalves", "fixture\nhalves", "early vs\nlate", "future\n2024-01", "future\n2024-07", "future\n2025-01"]
    for ax, role in zip(axes, ["Batters", "Bowlers"]):
        x = np.arange(len(keys))
        ax.bar(x - 0.2, [res[role][k][0] for k in keys], 0.38, color=C["grey"], label="old")
        ax.bar(x + 0.2, [res[role][k][1] for k in keys], 0.38, color=C["blue"] if role == "Batters" else C["teal"], label="new (final)")
        ax.set_xticks(x, short, fontsize=7)
        ax.set_title(role)
    axes[0].set_ylabel("correlation")
    axes[0].legend(fontsize=8)
    save(fig, "f13_oldnew")


# ---------------------------------------------------------------- 14 rank ranges
def fig_caterpillar():
    for role, picks, cc in [("batters", P31_BAT, C["blue"]), ("bowlers", P31_BOWL, C["teal"])]:
        t = pd.read_csv(OUT / "final" / f"final_top10_{role}.csv").head(25)
        lo = t.rank_range_90.str.split("-").str[0].astype(int)
        hi = t.rank_range_90.str.split("-").str[1].astype(int)
        fig, ax = plt.subplots(figsize=(7.2, 5.6))
        y = np.arange(len(t))
        ax.axvspan(0.5, 10.5, color=cc, alpha=0.06)
        ax.hlines(y, lo, hi, color=MUTED, lw=1.4)
        col = [cc if n in picks else C["grey"] for n in t.name]
        ax.scatter(t["rank"], y, color=col, s=30, zorder=3)
        for i, (n, r_) in enumerate(zip(t.name, t["rank"])):
            mark = "  (picked)" if n in picks and r_ > 10 else ("  (not picked)" if n not in picks and r_ <= 10 else "")
            ax.text(hi.iloc[i] + 1.5, i, f"{t['top10_in_resamples_%'].iloc[i]:.0f}%{mark}", va="center", fontsize=7, color=MUTED)
        ax.set_yticks(y, [f"{r_}. {n}" for r_, n in zip(t["rank"], t.name)], fontsize=7.5)
        ax.invert_yaxis()
        ax.set_xscale("log")
        ax.set_xlim(0.8, 320)
        ax.set_xticks([1, 2, 5, 10, 20, 50, 100, 200], ["1", "2", "5", "10", "20", "50", "100", "200"])
        ax.set_xlabel("rank (dot) and 90% range over 300 whole-fixture resamples (line); % = share of resamples in top 10")
        ax.set_title(f"{role.capitalize()}: combined-pool top 25 with uncertainty (shaded = top 10)")
        save(fig, f"f14_ranges_{role}")


# ---------------------------------------------------------------- 15 Ashutosh
def fig_ashutosh():
    line = next(l for l in (OUT / "final" / "17_final_checks.md").read_text().split("\n") if l.startswith("Per-match F"))
    v = [float(x) for x in line.split(":")[1].split(",")]
    FACTS["ashutosh"] = {"matches": len(v), "best_share_%": round(100 * v[0] / sum(v)), "best3_share_%": round(100 * sum(v[:3]) / sum(v))}
    fig, ax = plt.subplots(figsize=(7, 2.6))
    ax.bar(range(1, len(v) + 1), v, color=[C["red"] if i == 0 else (C["blue"] if x > 0 else C["grey"]) for i, x in enumerate(v)])
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xlabel("Ashutosh Sharma's matches (last 4 years), best to worst")
    ax.set_ylabel("F in that match")
    ax.set_title(f"One innings = {FACTS['ashutosh']['best_share_%']}% of his total F; best three = {FACTS['ashutosh']['best3_share_%']}%")
    save(fig, "f15_ashutosh")


# ---------------------------------------------------------------- 16 opponents (bowlers)
def fig_opponents():
    t = pd.read_csv(OUT / "final" / "deep_dive_opponents_bowlers.csv", index_col=0)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    col = [C["red"] if n == "Taskin Ahmed" else (C["teal"] if n in P31_BOWL else C["grey"]) for n in t.index]
    ax.scatter(t["avg_opp_strength"], t["pressure_value_vs_tough"], s=40, color=col, zorder=3)
    for n, r in t.iterrows():
        ax.annotate(n, (r.avg_opp_strength, r.pressure_value_vs_tough), xytext=(4, 3), textcoords="offset points", fontsize=7)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xlabel("average strength of batters faced (higher = tougher)")
    ax.set_ylabel("value per 100 pressure balls\nvs the toughest quarter of batters")
    ax.set_title("Taskin Ahmed faced weak batting and struggled against strong batters")
    save(fig, "f16_opponents")


# ---------------------------------------------------------------- 17 final checks percentiles
def fig_checks():
    for role, picks, cols, labels in [
        ("batters", P31_BAT, ["SR_4y_pctile", "press_SR_4y_pctile", "press_balls_per_out_4y_pctile"],
         ["strike rate", "pressure strike rate", "pressure balls per dismissal"]),
        ("bowlers", P31_BOWL, ["economy_pctile", "press_economy_pctile", "press_dot_%_pctile", "press_balls_per_wkt_pctile"],
         ["economy", "pressure economy", "pressure dot %", "pressure balls per wicket"])]:
        t = pd.read_csv(OUT / "final" / f"final_checks_{role}.csv").set_index("name").reindex(picks)
        fig, ax = plt.subplots(figsize=(7, 3.4))
        y = np.arange(len(picks))
        for k, (c_, lab, cc) in enumerate(zip(cols, labels, [C["grey"], C["blue"], C["orange"], C["teal"]])):
            ax.scatter(t[c_], y + (k - (len(cols) - 1) / 2) * 0.16, color=cc, s=22, label=lab, zorder=3)
        ax.axvline(50, color=MUTED, lw=0.8, ls="--")
        ax.set_yticks(y, picks, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlim(0, 101)
        ax.set_xlabel("percentile in the main pool (100 = best)")
        ax.set_title(f"Final {role}: traditional numbers as a sense check")
        ax.legend(fontsize=7, loc="lower left", ncol=2)
        save(fig, f"f17_checks_{role}")


def main():
    keys = ["match_id", "innings", "innings_ball_num"]
    ms = pd.read_csv(OUT / "phase2" / "match_state.csv", low_memory=False,
                     usecols=keys + ["match_date", "ctype", "overid", "wkts_before", "phase"])
    s = p3.balls()
    fig_pipeline()
    fig_coverage(ms)
    fig_candidates()
    fig_calibration()
    pressure_figs(s, ms)
    fig_methods()
    fig_delta()
    fig_clarity()
    fig_tests()
    fig_trust()
    fig_oldnew()
    fig_caterpillar()
    fig_ashutosh()
    fig_opponents()
    fig_checks()
    FACTS["balls_total"] = int(len(ms))
    (out_dir("report") / "facts.json").write_text(json.dumps(FACTS, indent=1, default=str))
    print(json.dumps({k: v for k, v in FACTS.items() if k not in ("t21", "t32", "methods_reliability", "clarity", "shrinkage_summary")}, indent=1, default=str))
    print(sorted(p.name for p in FIG.glob("*.png")))


if __name__ == "__main__":
    main()
