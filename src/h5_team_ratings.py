import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from h3_prediction import TEST_SEASONS, build_dataset
from plotstyle import BLUE, GREY, ORANGE, save, save_results

warnings.filterwarnings("ignore", category=ConvergenceWarning)  # lasso on tiny alphas

VALIDATION_SEASONS = [2022, 2023, 2024]  # 2021 is only history for the first fits
TAUS = [60, 120, 240, 480]
ALPHAS = {"OLS": [None], "Ridge": [0.3, 1, 3, 10, 30], "Lasso": [0.01, 0.03, 0.1, 0.3]}
HOME_SCALE = 10  # so the penalty hardly shrinks the home term


def new_model(kind, alpha):
    if kind == "OLS":
        return LinearRegression()
    if kind == "Ridge":
        return Ridge(alpha=alpha)
    return Lasso(alpha=alpha, max_iter=5000)


def design_matrix(team, opp, home, teams):  # offence cols, defence cols, home col
    n = len(teams)
    col = {t: i for i, t in enumerate(teams)}
    X = np.zeros((len(team), 2 * n + 1))
    rows = np.arange(len(team))
    X[rows, [col[t] for t in team]] = 1
    X[rows, [n + col[t] for t in opp]] = 1
    X[:, -1] = np.asarray(home) * HOME_SCALE
    return X


def walk_forward(games, teams, kind, alpha, tau, seasons):  # refit before each match day on earlier games only
    home_court = (~games["neutral"]).astype(int)
    X_home = design_matrix(games["home_team"], games["away_team"], home_court, teams)
    X_away = design_matrix(games["away_team"], games["home_team"], np.zeros(len(games)), teams)
    y_home = games["home_pts"].to_numpy(float)
    y_away = games["away_pts"].to_numpy(float)
    dates = games["date"].to_numpy()
    to_predict = games["season"].isin(seasons).to_numpy()

    pred = np.full(len(games), np.nan)
    for day in np.unique(dates[to_predict]):
        past = dates < day
        age = (day - dates[past]) / np.timedelta64(1, "D")
        w = np.exp(-age / tau)
        keep = w > 0.001  # very old games have almost no weight, skip them
        w = w[keep] / w[keep].mean()

        X = np.vstack([X_home[past][keep], X_away[past][keep]])
        y = np.concatenate([y_home[past][keep], y_away[past][keep]])
        model = new_model(kind, alpha).fit(X, y, sample_weight=np.concatenate([w, w]))

        today = (dates == day) & to_predict
        pred[today] = model.predict(X_home[today]) - model.predict(X_away[today])
    return pred


def scores(y, p):
    return {"accuracy": accuracy_score(y, p > 0.5), "log_loss": log_loss(y, p),
            "brier": brier_score_loss(y, p), "auc": roc_auc_score(y, p)}


def per_game_log_loss(y, p):
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def main():
    games, _, elo_params = build_dataset()  # same games and Elo feature as H3
    teams = sorted(set(games["home_team"]) | set(games["away_team"]))
    val = games["season"].isin(VALIDATION_SEASONS).to_numpy()
    test = games["season"].isin(TEST_SEASONS).to_numpy()
    y_val = games["home_win"].to_numpy()[val]
    y = games["home_win"].to_numpy()[test]
    margin = games["margin"].to_numpy()

    tuning = []  # pick tau and alpha by validation RMSE
    best = {}
    for kind, alphas in ALPHAS.items():
        for alpha in alphas:
            for tau in TAUS:
                pred = walk_forward(games, teams, kind, alpha, tau, VALIDATION_SEASONS)
                rmse = np.sqrt(np.mean((pred[val] - margin[val]) ** 2))
                tuning.append({"model": kind, "alpha": alpha, "tau": tau, "val_rmse": rmse})
                if kind not in best or rmse < best[kind]["val_rmse"]:
                    best[kind] = {"alpha": alpha, "tau": tau, "val_rmse": rmse}
        print(kind, best[kind], flush=True)

    probs = {}
    margins = {}
    fitted = {}
    for kind, b in best.items():
        pred = walk_forward(games, teams, kind, b["alpha"], b["tau"], VALIDATION_SEASONS + TEST_SEASONS)
        link = LogisticRegression().fit(pred[val].reshape(-1, 1), y_val)  # margin -> win probability
        probs["Team regression, " + kind] = link.predict_proba(pred[test].reshape(-1, 1))[:, 1]
        margins[kind] = pred[test]
        fitted[kind] = {"points_per_logit": 1 / link.coef_[0][0]}

    train = ~test
    elo = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))  # Elo model from H3
    elo.fit(games.loc[train, ["elo_diff", "home_court"]], games.loc[train, "home_win"])
    probs = {"Baseline: home team always wins": np.full(test.sum(), games.loc[train, "home_win"].mean()),
             "Elo": elo.predict_proba(games.loc[test, ["elo_diff", "home_court"]])[:, 1],
             **probs}

    rng = np.random.default_rng(42)
    boot = rng.integers(0, len(y), (5000, len(y)))
    season_of_test = games.loc[test, "season"].to_numpy()

    metrics = {}
    for name, p in probs.items():
        metrics[name] = scores(y, p)
        right = (p > 0.5) == y
        metrics[name]["accuracy_ci95"] = np.percentile(right[boot].mean(axis=1), [2.5, 97.5]).tolist()
        for season in TEST_SEASONS:
            metrics[name][f"log_loss_{season}"] = log_loss(y[season_of_test == season], p[season_of_test == season])
    for kind in best:
        error = margins[kind] - margin[test]
        metrics["Team regression, " + kind]["margin_rmse"] = np.sqrt(np.mean(error ** 2))
        metrics["Team regression, " + kind]["margin_mae"] = np.mean(np.abs(error))

    def compare(a, b):  # is model a better than model b?
        right_a = (probs[a] > 0.5) == y
        right_b = (probs[b] > 0.5) == y
        only_a = int((right_a & ~right_b).sum())
        only_b = int((~right_a & right_b).sum())
        gain = per_game_log_loss(y, probs[b]) - per_game_log_loss(y, probs[a])
        boot_gain = gain[boot].mean(axis=1)
        return {"accuracy_gain": right_a.mean() - right_b.mean(),
                "discordant": [only_a, only_b],
                "mcnemar_p_one_sided": stats.binomtest(only_a, only_a + only_b, 0.5, alternative="greater").pvalue,
                "log_loss_gain": gain.mean(),
                "log_loss_gain_ci95": np.percentile(boot_gain, [2.5, 97.5]).tolist(),
                "log_loss_gain_bootstrap_p": (boot_gain <= 0).mean(),
                "log_loss_gain_paired_t_p": stats.ttest_1samp(gain, 0, alternative="greater").pvalue}

    comparisons = {
        "Ridge vs baseline": compare("Team regression, Ridge", "Baseline: home team always wins"),
        "Ridge vs Elo": compare("Team regression, Ridge", "Elo"),
        "Ridge vs OLS": compare("Team regression, Ridge", "Team regression, OLS"),
        "Lasso vs OLS": compare("Team regression, Lasso", "Team regression, OLS"),
    }

    last_date = games["date"].max()  # ratings as of the last game
    age = ((last_date - games["date"]) / np.timedelta64(1, "D")).to_numpy()
    home_court = (~games["neutral"]).astype(int)
    X = np.vstack([design_matrix(games["home_team"], games["away_team"], home_court, teams),
                   design_matrix(games["away_team"], games["home_team"], np.zeros(len(games)), teams)])
    y_all = np.concatenate([games["home_pts"], games["away_pts"]]).astype(float)
    current = sorted(set(games.loc[games["season"] == games["season"].max(), "home_team"]))
    n = len(teams)

    ratings = {}
    nonzero = {}
    for kind, b in best.items():
        w = np.exp(-age / b["tau"])
        w = w / w.mean()
        coef = new_model(kind, b["alpha"]).fit(X, y_all, sample_weight=np.concatenate([w, w])).coef_
        off = np.array([coef[teams.index(t)] for t in current])
        dfn = np.array([coef[n + teams.index(t)] for t in current])
        off = off - off.mean()  # 0 = average club this season
        dfn = dfn - dfn.mean()
        ratings[kind] = {t: {"offence": o, "defence": d, "net": o - d} for t, o, d in zip(current, off, dfn)}
        nonzero[kind] = int((np.abs(coef[:-1]) > 1e-8).sum())
        fitted[kind]["home_advantage_points"] = coef[-1] * HOME_SCALE

    results = {"test_games": int(test.sum()), "validation_games": int(val.sum()),
               "n_clubs": n, "n_coefficients": 2 * n + 1, "chosen": best, "tuning": tuning,
               "metrics": metrics, "comparisons": comparisons, "fitted": fitted,
               "nonzero_team_coefficients": nonzero, "ratings_date": str(last_date.date()), "ratings": ratings,
               "elo_params": elo_params}
    save_results("h5_team_ratings.json", results)

    cols = ["accuracy", "log_loss", "log_loss_2025", "log_loss_2026", "brier", "auc", "margin_rmse"]
    print(pd.DataFrame(metrics).T[cols].astype(float).round(4).to_string())
    for name, c in comparisons.items():
        print(f"{name}: accuracy {c['accuracy_gain']:+.3f} (McNemar p = {c['mcnemar_p_one_sided']:.3f}), "
              f"log loss {c['log_loss_gain']:+.4f}, bootstrap p = {c['log_loss_gain_bootstrap_p']:.3f}, "
              f"t-test p = {c['log_loss_gain_paired_t_p']:.3f}")
    print("non-zero team coefficients:", nonzero, "of", 2 * n)
    print("home advantage (points):", {k: round(v["home_advantage_points"], 2) for k, v in fitted.items()})

    plot_log_loss(metrics, int(test.sum()))
    plot_ratings(ratings["Ridge"], current, last_date)
    plot_shrinkage(ratings, current)


def plot_log_loss(metrics, n_test):
    names = list(metrics)
    ll = np.array([metrics[n]["log_loss"] for n in names])
    colors = [GREY, GREY] + [BLUE] * (len(names) - 2)  # the first two are reference models
    fig, ax = plt.subplots(figsize=(6.5, 2.9))
    ypos = np.arange(len(names))[::-1]
    ax.scatter(ll, ypos, color=colors, s=40, zorder=2)
    for yi, v in zip(ypos, ll):
        ax.text(v + 0.0015, yi, f"{v:.3f}", va="center", fontsize=9)
    ax.set_yticks(ypos, names)
    ax.set_ylim(-0.6, len(names) - 0.4)
    ax.set_xlim(ll.min() - 0.01, ll.max() + 0.01)
    ax.set_xlabel(f"Log loss on {n_test} test games (lower is better)")
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ax.set_title("Log loss of each model on the test seasons")
    save(fig, "h5_model_log_loss.png")


def plot_ratings(r, current, last_date):
    offs = np.array([r[t]["offence"] for t in current])
    dfns = -np.array([r[t]["defence"] for t in current])  # flip sign so that higher = better defence
    fig, ax = plt.subplots(figsize=(6, 5.5))
    ax.axhline(0, color=GREY, lw=1)
    ax.axvline(0, color=GREY, lw=1)
    ax.scatter(offs, dfns, s=30, color=BLUE, zorder=3)
    for t, x, yv in zip(current, offs, dfns):
        ax.annotate(t, (x, yv), textcoords="offset points", xytext=(5, 3), fontsize=8.5)
    lim = max(np.abs(offs).max(), np.abs(dfns).max()) * 1.2
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("Offence: points scored per game vs league average")
    ax.set_ylabel("Defence: points allowed per game below league average")
    ax.grid(axis="x")
    ax.set_title(f"Ridge team ratings on {last_date:%d %B %Y} (top right = better)")
    save(fig, "h5_team_ratings.png")


def plot_shrinkage(ratings, current):
    order = sorted(current, key=lambda t: ratings["OLS"][t]["net"])
    ols_net = [ratings["OLS"][t]["net"] for t in order]
    ridge_net = [ratings["Ridge"][t]["net"] for t in order]
    fig, ax = plt.subplots(figsize=(6.5, 0.28 * len(order) + 1.2))
    ypos = np.arange(len(order))
    ax.hlines(ypos, ols_net, ridge_net, color="#cfcfcf", lw=2, zorder=1)
    ax.scatter(ols_net, ypos, color=ORANGE, s=30, zorder=2, label="OLS")
    ax.scatter(ridge_net, ypos, color=BLUE, s=30, zorder=2, label="Ridge")
    ax.axvline(0, color=GREY, lw=1)
    ax.set_yticks(ypos, order)
    ax.set_xlabel("Net rating (points per game vs an average club)")
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    ax.set_title("Net team ratings: OLS vs ridge regression")
    save(fig, "h5_shrinkage.png")


if __name__ == "__main__":
    main()
