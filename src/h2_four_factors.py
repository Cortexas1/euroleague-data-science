from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from plotstyle import BLUE, GREY, PROCESSED, save, save_results

FACTORS = ["d_efg", "d_tov_pct", "d_orb_pct", "d_ft_rate"]
LABELS = ["Shooting (eFG%)", "Turnovers (TOV%)", "Off. rebounding (ORB%)", "Free throws (FTA/FGA)"]
N_BOOT = 2000


def r_squared(X, y):
    if X.shape[1] == 0:
        return 0.0
    return sm.OLS(y, sm.add_constant(X)).fit().rsquared


def dominance_analysis(X, y):  # Shapley share of R^2 for each factor
    k = X.shape[1]
    shares = np.zeros(k)
    for i in range(k):
        others = [j for j in range(k) if j != i]
        gains_by_size = []
        for size in range(k):
            gains = [r_squared(X[:, list(s) + [i]], y) - r_squared(X[:, list(s)], y)
                     for s in combinations(others, size)]
            gains_by_size.append(np.mean(gains))
        shares[i] = np.mean(gains_by_size)
    return shares


def main():
    games = pd.read_csv(PROCESSED / "games.csv")
    sd = games[FACTORS].std()
    X = ((games[FACTORS] - games[FACTORS].mean()) / sd).to_numpy()
    margin = games["margin"].to_numpy(float)
    win = games["home_win"].to_numpy()

    ols = sm.OLS(margin, sm.add_constant(X)).fit()
    logit = sm.Logit(win, sm.add_constant(X)).fit(disp=False)
    print(ols.summary(xname=["const"] + FACTORS).tables[1])
    print(logit.summary(xname=["const"] + FACTORS).tables[1])

    cv_model = make_pipeline(StandardScaler(), LogisticRegression())  # 10-fold CV, scaling inside the folds
    cv_acc = cross_val_score(cv_model, games[FACTORS], win, cv=10, scoring="accuracy").mean()
    print(f"OLS R2 = {ols.rsquared:.3f}, logit pseudo-R2 = {logit.prsquared:.3f}, CV accuracy = {cv_acc:.3f}")

    rng = np.random.default_rng(42)  # bootstrap over games
    boot_ols, boot_logit = [], []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(X), len(X))
        Xb = sm.add_constant(X[i])
        boot_ols.append(np.linalg.lstsq(Xb, margin[i], rcond=None)[0][1:])
        boot_logit.append(sm.Logit(win[i], Xb).fit(disp=False).params[1:])
    boot_ols = np.abs(np.array(boot_ols))
    boot_logit = np.abs(np.array(boot_logit))

    def summarise(boot, coefs):
        out = {}
        for j, f in enumerate(FACTORS):
            out[f] = {"coef": coefs[j], "abs_coef_ci95": np.percentile(boot[:, j], [2.5, 97.5]).tolist()}
        out["share_boot_efg_largest"] = (boot[:, 0] > boot[:, 1:].max(axis=1)).mean()
        out["ratio_efg_to_second"] = abs(coefs[0]) / np.sort(np.abs(coefs[1:]))[-1]
        return out

    ols_summary = summarise(boot_ols, ols.params[1:])
    logit_summary = summarise(boot_logit, logit.params[1:])
    print("eFG largest in", ols_summary["share_boot_efg_largest"], "of bootstrap samples (OLS)")

    per_pp = {f: ols.params[j + 1] / sd[f] / 100 for j, f in enumerate(FACTORS)}  # per pp, not per SD
    print("points of margin per percentage point:", {f: round(v, 2) for f, v in per_pp.items()})

    shares = dominance_analysis(X, margin)
    print("share of R2:", dict(zip(FACTORS, shares.round(3))))

    real = games[~games["neutral"]]  # where does home advantage come from?
    raw = sm.OLS(real["margin"], sm.add_constant(real[FACTORS])).fit()
    home_edge = {}
    for f in FACTORS:
        home_edge[f] = {"mean_home_minus_away_pp": 100 * real[f].mean(),
                        "points": raw.params[f] * real[f].mean()}
    print("home edge by factor:", {f: round(v["points"], 2) for f, v in home_edge.items()})
    print(f"home margin {real['margin'].mean():.2f}, left unexplained (intercept) {raw.params['const']:.2f}")

    results = {
        "n_games": len(games),
        "raw_sd_of_differentials": sd.to_dict(),
        "ols": {"r2": ols.rsquared, **ols_summary},
        "logit": {"pseudo_r2": logit.prsquared, "cv10_accuracy": cv_acc,
                  "odds_ratio_per_sd": dict(zip(FACTORS, np.exp(logit.params[1:]))), **logit_summary},
        "points_per_percentage_point": per_pp,
        "dominance_share_of_r2": dict(zip(FACTORS, shares)),
        "correlations_between_factors": games[FACTORS].corr().round(3).to_dict(),
        "home_advantage_sources": {"games": len(real), "mean_home_margin": real["margin"].mean(),
                                   "by_factor": home_edge, "unexplained_points": raw.params["const"]},
    }
    save_results("h2_four_factors.json", results)

    plot_effects(np.abs(ols.params[1:]), np.percentile(boot_ols, [2.5, 97.5], axis=0))
    plot_home_edge(home_edge, raw.params["const"])


def plot_effects(effect, ci):
    order = np.argsort(effect)
    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    ypos = np.arange(len(FACTORS))
    ax.barh(ypos, effect[order], height=0.6, color=BLUE)
    for yi, i in zip(ypos, order):
        ax.text(effect[i] + 0.15, yi, f"{effect[i]:.1f}", va="center", fontsize=9)
    ax.set_yticks(ypos, [LABELS[i] for i in order])
    ax.set_xlim(0, effect.max() * 1.12)
    ax.set_xlabel("Points of final margin per 1 SD advantage")
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ax.set_title("Effect of each of the four factors on the final margin")
    save(fig, "h2_four_factors_effect.png")


def plot_home_edge(home_edge, unexplained):
    names = LABELS + ["Not explained by the factors"]
    points = [home_edge[f]["points"] for f in FACTORS] + [unexplained]
    fig, ax = plt.subplots(figsize=(6.5, 2.9))
    ypos = np.arange(len(names))[::-1]
    ax.barh(ypos, points, height=0.6, color=[BLUE] * len(FACTORS) + [GREY])
    for yi, v in zip(ypos, points):
        ax.text(v + 0.04, yi, f"{v:.2f}", va="center", fontsize=9)
    ax.set_yticks(ypos, names)
    ax.set_xlim(0, max(points) * 1.15)
    ax.set_xlabel(f"Points of home margin (total {sum(points):.2f})")
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ax.set_title("Where the home team's average margin comes from")
    save(fig, "h2_home_advantage_sources.png")


if __name__ == "__main__":
    main()
