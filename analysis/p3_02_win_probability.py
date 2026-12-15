"""Phase 3: win-probability (WP) model and leverage for every ball.

Plain-language idea
  * Win probability = the batting side's chance of winning, given only the match situation before the
    ball (runs, wickets, balls left, target). Team strength is deliberately ignored (T6).
  * Leverage = how much this ball *could* swing that chance: the average size of the WP change over
    everything that might happen on the ball, weighted by how likely each outcome is in that situation.
    Scaled so the average ball = 1.0 (leverage index, LI).
  * WPA (win probability added) = the swing that actually happened on the ball (used in Phase 4).

Method (T6, WASP-style "work backwards" model)
  1. Ball-outcome model: chance of each outcome (0, 1, 2, 3, 4, 6 runs, wicket, wide/no-ball) given balls
     left, wickets in hand and (in a chase) the required rate. Learned from the supplied data.
  2. Chase: work backwards from the last ball. With 0 balls left you have won if the target is reached,
     tied if 1 short, else lost. Each earlier state's WP = sum over outcomes of chance x WP of the next state.
  3. First innings: the same backwards pass gives the distribution of runs still to come; WP = average of
     (1 - chasing side's WP at the start of the chase) over that distribution. So the first innings flows
     smoothly into the chase.
  Checked out-of-sample (5 folds grouped by match) against a gradient-boosting classifier and a coin flip.

Reads outputs/phase2/match_state.csv. Writes outputs/phase3/wp_leverage.csv and 01_win_probability.md.
Run: .venv/bin/python analysis/p3_02_win_probability.py
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

from common import OUT, SUPPLIED_CTYPES, out_dir, phase_path, player_names

SEED = 7
OUTCOMES = ["0", "1", "2", "3", "4", "6", "W", "X"]   # runs off a legal ball, wicket, wide/no-ball
RUNS = np.array([0, 1, 2, 3, 4, 6])                   # runs for the first six outcomes
B, W, NMAX, RMAX = 120, 10, 600, 300                   # max balls, wickets, runs needed, runs still to come
L: list[str] = []


def say(s=""):
    s = str(s)
    print(s)
    L.append(s)


def load():
    s = pd.read_csv(phase_path("phase2") / "match_state.csv", low_memory=False)
    s["bat_won"] = (s.batting_team_id == s.win_team_id).astype(int)
    tied = s.result.str.contains("tie", case=False, na=False) | s.match_id.isin(s.loc[s.is_super_over, "match_id"])
    # Rows used to learn and test: regular innings, reliable state (P9), a decided winner, not a tie (T7)
    s["train"] = (~s.is_super_over) & s.state_ok & ~s.no_result & s.win_team_id.notna() & ~tied
    runs = s.total.clip(upper=6).replace(5, 4)
    s["outcome"] = np.where(~s.legal, "X", np.where(s.is_wicket, "W", runs.astype(int).astype(str)))
    return s


# ---------- 1. ball-outcome models ----------
def outcome_model():
    return HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_leaf_nodes=15,
                                          min_samples_leaf=500, l2_regularization=5.0, random_state=SEED)


def x_first(b, w):
    return np.c_[b, w]


def x_chase(b, w, n):
    return np.c_[b, w, np.clip(n * 6 / np.maximum(b, 1), 0, 36)]


def fit_outcomes(d):
    """Fit both outcome models on regular balls of decided matches (any state_ok ball would do; same set as WP)."""
    f = d[d.innings == 1]
    c = d[(d.innings == 2) & (d.need > 0)]
    m1 = outcome_model().fit(x_first(f.balls_left, f.wkts_in_hand), f.outcome)
    m2 = outcome_model().fit(x_chase(c.balls_left, c.wkts_in_hand, c.need), c.outcome)
    return m1, m2


def probs(model, X):
    p = model.predict_proba(X)
    return p[:, [list(model.classes_).index(o) for o in OUTCOMES]]


def logit(p):
    return np.log(p / (1 - p))


def calibrate(p, ac):
    """Temperature scaling: logit(p') = a*logit(p) + c. Keeps the order of predictions and leaves exact 0/1 alone (T9)."""
    p = np.asarray(p, float)
    inside = (p > 0) & (p < 1)
    out = p.copy()
    out[inside] = 1 / (1 + np.exp(-(ac[0] * logit(p[inside]) + ac[1])))
    return out


def fit_calibration(p, y):
    from sklearn.linear_model import LogisticRegression
    i = (p > 0) & (p < 1)
    lr = LogisticRegression(C=1e6).fit(logit(p[i]).reshape(-1, 1), y[i])
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


# ---------- 2-3. backwards passes ----------
class WP:
    def __init__(self, d):
        m1, m2 = fit_outcomes(d)
        self.V = self._chase_table(m2)                 # V[b, w, n] = chasing side WP
        self.R = self._runs_to_come(m1)                # R[b, w, k] = P(k more runs this innings)
        self._first_tables: dict[int, np.ndarray] = {}
        self.cal = {1: (1.0, 0.0), 2: (1.0, 0.0)}      # set from cross-validation (T9)

    @staticmethod
    def _chase_table(m2):
        V = np.zeros((B + 1, W + 1, NMAX + 1))
        V[:, :, 0] = 1.0                               # target reached
        V[0, :, 1] = 0.5                               # last ball gone, 1 short: tie
        n = np.arange(1, NMAX + 1)
        for b in range(1, B + 1):
            bb, ww, nn = np.meshgrid([b], np.arange(1, W + 1), n, indexing="ij")
            p = probs(m2, x_chase(bb.ravel(), ww.ravel(), nn.ravel())).reshape(W, NMAX, 8)
            for w in range(1, W + 1):
                pr = p[w - 1]
                legal = sum(pr[:, k] * V[b - 1, w, np.maximum(n - r, 0)] for k, r in enumerate(RUNS))
                legal = legal + pr[:, 6] * V[b - 1, w - 1, n]
                for i in range(NMAX):                  # wide/no-ball: 1 run, same ball count
                    V[b, w, i + 1] = legal[i] + pr[i, 7] * V[b, w, i]
        return np.clip(V, 0.0, 1.0)                    # remove floating-point overshoot (e.g. 1.0000000000000002)

    @staticmethod
    def _runs_to_come(m1):
        R = np.zeros((B + 1, W + 1, RMAX + 1))
        R[0, :, 0] = 1.0
        R[:, 0, 0] = 1.0
        bb, ww = np.meshgrid(np.arange(1, B + 1), np.arange(1, W + 1), indexing="ij")
        P = probs(m1, x_first(bb.ravel(), ww.ravel())).reshape(B, W, 8)
        for b in range(1, B + 1):
            for w in range(1, W + 1):
                pr = P[b - 1, w - 1]
                a = np.zeros(RMAX + 1)
                for k, r in enumerate(RUNS):
                    a[r:] += pr[k] * R[b - 1, w, :RMAX + 1 - r]
                a += pr[6] * R[b - 1, w - 1]
                out = np.zeros(RMAX + 1)
                out[0] = a[0]
                for i in range(1, RMAX + 1):           # wide/no-ball adds a run without using a ball
                    out[i] = a[i] + pr[7] * out[i - 1]
                R[b, w] = out / out.sum()
        return R

    def _first_table(self, sched):
        """T[b, w, score] = batting-first side's WP; chase starts with `sched` balls."""
        if sched not in self._first_tables:
            g = 1 - self.V[sched, W, np.clip(np.arange(RMAX + 2 * RMAX + 2) + 1, 0, NMAX)]
            G = np.array([g[s:s + RMAX + 1] for s in range(RMAX + 1)])          # G[score, k] = 1 - V(score+k+1)
            self._first_tables[sched] = np.clip(np.einsum("bwk,sk->bws", self.R, G), 0.0, 1.0)
        return self._first_tables[sched]

    def chase(self, need, wkts, balls):
        need, wkts, balls = (np.asarray(a, float) for a in (need, wkts, balls))
        return calibrate(self.V[np.clip(balls, 0, B).astype(int), np.clip(wkts, 0, W).astype(int),
                                np.clip(need, 0, NMAX).astype(int)], self.cal[2])

    def first(self, score, wkts, balls, sched):
        score, wkts, balls, sched = (np.asarray(a, float) for a in (score, wkts, balls, sched))
        out = np.empty(len(score))
        for sc in np.unique(sched):
            i = sched == sc
            T = self._first_table(int(min(sc, B)))
            out[i] = T[np.clip(balls[i], 0, B).astype(int), np.clip(wkts[i], 0, W).astype(int),
                       np.clip(score[i], 0, RMAX).astype(int)]
        return calibrate(out, self.cal[1])

    def at(self, inn, score, wkts, balls, sched, target):
        need = np.where(inn == 2, np.nan_to_num(target) - score, 1)
        return np.where(inn == 1, self.first(score, wkts, balls, sched), self.chase(need, wkts, balls))


def chase_sched(d):
    """Balls the chasing side will get (second innings schedule), used to value the end of the first innings."""
    s2 = d.groupby("match_id").apply(lambda g: g.loc[g.innings == 2, "sched_balls"].max(), include_groups=False)
    return d.match_id.map(s2).fillna(d.sched_balls).clip(upper=B).to_numpy()


def predict_wp(wp, d):
    return wp.at(d.innings.to_numpy(), d.score_before.to_numpy(), d.wkts_in_hand.to_numpy(),
                 d.balls_left.to_numpy(), chase_sched(d), d.target.to_numpy(float))


# ---------- validation ----------
def gbm_wp(mono):
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=1000,
                                          l2_regularization=5.0, monotonic_cst=mono, random_state=SEED)


def cross_validate(d):
    t = d[d.train].reset_index(drop=True)
    y = t.bat_won.to_numpy()
    p_dp, p_gb = np.zeros(len(t)), np.zeros(len(t))
    gb_feats = {1: (["score_before", "wkts_in_hand", "balls_left", "sched_balls"], [1, 1, 1, 0]),
                2: (["need", "wkts_in_hand", "balls_left"], [-1, 1, 1])}
    for k, (tr, te) in enumerate(GroupKFold(n_splits=5).split(t, y, t.match_id)):
        wp = WP(t.iloc[tr])
        p_dp[te] = predict_wp(wp, t.iloc[te])
        for inn, (f, mono) in gb_feats.items():
            a, b_ = tr[t.innings.iloc[tr].to_numpy() == inn], te[t.innings.iloc[te].to_numpy() == inn]
            p_gb[b_] = gbm_wp(mono).fit(t.loc[a, f], y[a]).predict_proba(t.loc[b_, f])[:, 1]
        print(f"  fold {k + 1}/5 done")
    rows, cals, params = [], {}, {}
    p_raw = p_dp.copy()
    for inn in [1, 2]:
        i = t.innings.to_numpy() == inn
        params[inn] = fit_calibration(p_raw[i], y[i])
        p_dp[i] = calibrate(p_raw[i], params[inn])
    for inn in [1, 2]:
        i = t.innings.to_numpy() == inn
        rows.append({"innings": inn, "model": "backwards, uncalibrated", "log_loss": log_loss(y[i], p_raw[i].clip(1e-4, 1 - 1e-4)),
                     "brier": brier_score_loss(y[i], p_raw[i]), "auc": roc_auc_score(y[i], p_raw[i])})
        for name, p in [("backwards + calibrated (chosen)", p_dp), ("gradient boosting", p_gb), ("coin flip", np.full(len(y), .5))]:
            rows.append({"innings": inn, "model": name, "log_loss": log_loss(y[i], p[i].clip(1e-4, 1 - 1e-4)),
                         "brier": brier_score_loss(y[i], p[i]), "auc": roc_auc_score(y[i], p[i]) if p[i].std() else .5})
        last = i & (t.balls_left.to_numpy() <= 12)
        for name, p in [("backwards + calibrated (chosen)", p_dp), ("gradient boosting", p_gb)]:
            rows.append({"innings": f"{inn}, last 12 balls", "model": name,
                         "log_loss": log_loss(y[last], p[last].clip(1e-4, 1 - 1e-4)),
                         "brier": brier_score_loss(y[last], p[last]), "auc": roc_auc_score(y[last], p[last])})
        sup = i & t.ctype.isin(SUPPLIED_CTYPES).to_numpy()
        for name, p in [("backwards + calibrated (chosen), supplied balls only", p_dp), ("gradient boosting, supplied balls only", p_gb)]:
            rows.append({"innings": inn, "model": name, "log_loss": log_loss(y[sup], p[sup].clip(1e-4, 1 - 1e-4)),
                         "brier": brier_score_loss(y[sup], p[sup]), "auc": roc_auc_score(y[sup], p[sup])})
        cals[inn] = (pd.DataFrame({"p": p_dp[i], "y": y[i]}).assign(bin=lambda x: pd.cut(x.p, np.linspace(0, 1, 11)))
                     .groupby("bin", observed=True).agg(balls=("y", "size"), predicted=("p", "mean"), actual=("y", "mean")))
    return pd.DataFrame(rows), cals, params


# ---------- leverage ----------
def leverage(d, wp, m1, m2):
    inn, sched2, tgt = d.innings.to_numpy(), chase_sched(d), d.target.to_numpy(float)
    sc0, w0, b0 = d.score_before.to_numpy(), d.wkts_in_hand.to_numpy(), d.balls_left.to_numpy()
    before = wp.at(inn, sc0, w0, b0, sched2, tgt)
    pr = np.where((inn == 1)[:, None], probs(m1, x_first(b0, w0)),
                  probs(m2, x_chase(b0, w0, np.nan_to_num(tgt) - sc0)))
    swing = np.zeros(len(d))
    for k, o in enumerate(OUTCOMES):
        runs, wkt, legal = {"W": (0, 1, 1), "X": (1, 0, 0)}.get(o, (int(o) if o.isdigit() else 0, 0, 1))
        swing += pr[:, k] * np.abs(wp.at(inn, sc0 + runs, w0 - wkt, b0 - legal, sched2, tgt) - before)
    after = wp.at(inn, sc0 + d.total.to_numpy(), w0 - d.is_wicket.astype(int).to_numpy(),
                  b0 - d.legal.astype(int).to_numpy(), sched2, tgt)
    return before, after, swing


def main():
    d = load()
    say("# Phase 3: win probability and leverage\n")
    say(f"Balls used to learn and test (regular innings, reliable state, decided result, no ties): "
        f"{int(d.train.sum()):,} from {d[d.train].match_id.nunique()} matches.\n")

    say("## 1. Is the model any good? (out-of-sample, 5 folds grouped by match)\n")
    say("Lower log loss / Brier = better; AUC: 0.5 = guessing, 1.0 = perfect.")
    res, cals, params = cross_validate(d)
    say("```\n" + res.round(4).to_string(index=False) + "\n```")
    res.to_csv(out_dir("phase3") / "wp_cv.csv", index=False)
    say("Calibration (T9), logit(p') = a*logit(p) + c: " + "; ".join(
        f"innings {k}: a={a:.3f}, c={c:.3f}" for k, (a, c) in params.items())
        + ". a < 1 means the raw model was overconfident and is pulled towards 50%.")
    for inn, cal in cals.items():
        say(f"Calibration of the chosen model, innings {inn} (does a predicted 70% win 70% of the time?):\n```\n"
            + cal.round(3).to_string() + "\n```")

    t = d[d.train]
    wp = WP(t)
    wp.cal = params
    m1, m2 = fit_outcomes(t)

    say("\n## 2. Sanity checks on situations everyone understands\n")
    ex = pd.DataFrame([
        ("Chase starts: target 160, 20 overs", 160, 10, 120), ("Chase starts: target 180, 20 overs", 180, 10, 120),
        ("Chase starts: target 220, 20 overs", 220, 10, 120), ("Need 60 off 36, 7 wkts in hand", 60, 7, 36),
        ("Need 60 off 36, 2 wkts in hand", 60, 2, 36), ("Need 12 off 6, 5 wkts", 12, 5, 6),
        ("Need 12 off 6, 1 wkt", 12, 1, 6), ("Need 2 off 1, 3 wkts", 2, 3, 1), ("Need 5 off 1, 6 wkts", 5, 6, 1),
        ("Need 10 off 1, 8 wkts (impossible)", 10, 8, 1), ("Need 30 off 12, 8 wkts", 30, 8, 12),
    ], columns=["situation", "need", "wkts", "balls"])
    ex["chasing_side_wp"] = wp.chase(ex.need, ex.wkts, ex.balls).round(3)
    say("```\n" + ex.to_string(index=False) + "\n```")
    ex1 = pd.DataFrame([("Batting first: 0/0 at the start", 0, 10, 120), ("Batting first: 50/0 after 6 overs", 50, 10, 84),
                        ("Batting first: 50/4 after 6 overs", 50, 6, 84), ("Batting first: 200/5 final", 200, 5, 0),
                        ("Batting first: 140/9 final", 140, 1, 0), ("Batting first: 140/9, 1 ball left", 140, 1, 1)],
                       columns=["situation", "score", "wkts", "balls"])
    ex1["batting_side_wp"] = wp.first(ex1.score, ex1.wkts, ex1.balls, np.full(len(ex1), 120)).round(3)
    say("```\n" + ex1.to_string(index=False) + "\n```")

    sc = d[~d.is_super_over & d.state_ok].copy()
    before, after, swing = leverage(sc, wp, m1, m2)
    sc["wp_before"], sc["wp_after"], sc["swing"] = before, after, swing
    sc["wpa"] = sc.wp_after - sc.wp_before
    sc["li"] = sc.swing / sc.loc[~sc.no_result, "swing"].mean()

    say("\n## 3. Leverage index (LI): which balls carry the most pressure?\n")
    reg = sc[~sc.no_result]
    say("LI by innings and phase (average ball = 1.0):\n```\n"
        + reg.groupby(["innings", "phase"]).li.describe(percentiles=[.5, .9])[["count", "mean", "50%", "90%", "max"]]
        .round(2).to_string() + "\n```")
    say("Share of balls above each LI level:\n```\n" + pd.Series(
        {f"LI > {k}": f"{100 * (reg.li > k).mean():.1f}%" for k in [1, 1.5, 2, 3, 5]}).to_string() + "\n```")
    cols = ["match_id", "innings", "overid", "over_ball_num", "score_before", "wkts_before", "balls_left", "target",
            "wp_before", "li", "result"]
    say("Highest-leverage balls:\n```\n" + reg.nlargest(8, "li")[cols].round(2).to_string(index=False) + "\n```")
    say("Highest-leverage first-innings balls:\n```\n" + reg[reg.innings == 1].nlargest(5, "li")[cols].round(2)
        .to_string(index=False) + "\n```")
    say("Lowest-leverage death balls in chases (decided games, should be near 0):\n```\n"
        + reg[(reg.innings == 2) & (reg.balls_left <= 12)].nsmallest(3, "li")[cols[:-1]].round(3).to_string(index=False) + "\n```")

    close = (reg.innings == 2) & (reg.balls_left <= 30) & (reg.need >= 0.8 * reg.balls_left) & \
            (reg.need <= 2 * reg.balls_left) & (reg.wkts_before <= 8)
    say("Average LI for shortlisted situations (P7):\n```\n" + pd.Series({
        "all balls": reg.li.mean(),
        "N1 chase RRR >= 10": reg[(reg.innings == 2) & (reg.rrr >= 10) & (reg.balls_left >= 6)].li.mean(),
        "N2 close finish": reg[close].li.mean(), "knockouts": reg[reg.knock_out == 1].li.mean(),
        "death overs (any)": reg[reg.phase == "death"].li.mean(), "6th over": reg[reg.overid == 6].li.mean(),
        "first innings": reg[reg.innings == 1].li.mean(), "chase": reg[reg.innings == 2].li.mean(),
    }).round(2).to_string() + "\n```")

    so = d[d.is_super_over].copy()
    cap = float(reg.li.quantile(.99))
    so["li"] = cap
    for c in ["wp_before", "wp_after", "wpa", "swing"]:
        so[c] = np.nan
    say(f"\nSuper-over balls ({len(so)}): LI set to the 99th percentile of regular balls = {cap:.2f} (P2, T8).")

    keys = ["match_id", "innings", "innings_ball_num"]
    outp = pd.concat([sc, so])[keys + ["wp_before", "wp_after", "wpa", "swing", "li"]]
    outp.to_csv(out_dir("phase3") / "wp_leverage.csv", index=False)
    say(f"\nWrote outputs/phase3/wp_leverage.csv: {len(outp):,} balls "
        f"(48610's chase excluded per P9: {int((~d.state_ok).sum())} balls).")
    (out_dir("phase3") / "01_win_probability.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
