import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from plotstyle import BLUE, GREY, MUTED, PROCESSED, save, save_results

TRAIN_SEASONS = [2021, 2022, 2023, 2024]
TEST_SEASONS = [2025, 2026]
FORM_STATS = ["net_rating", "efg", "tov_pct", "orb_pct", "ft_rate",
              "opp_efg", "opp_tov_pct", "opp_orb_pct", "opp_ft_rate"]
FORM_WINDOW = 10
FORM_MIN_GAMES = 3
ELO_START = 1500
ELO_CARRY = 0.75  # rating share kept over the summer


def elo_diff(games, k, home_adv):  # games sorted by date
    rating = {}
    last_season = {}
    diffs = []
    for g in games.itertuples():
        for team in [g.home_team, g.away_team]:
            if team not in rating:
                rating[team] = ELO_START
            elif last_season[team] != g.season:
                rating[team] = ELO_START + ELO_CARRY * (rating[team] - ELO_START)  # new season: pull back towards 1500
            last_season[team] = g.season

        diff = rating[g.home_team] - rating[g.away_team]
        if not g.neutral:
            diff += home_adv
        diffs.append(diff)

        expected = 1 / (1 + 10 ** (-diff / 400))
        change = k * (g.home_win - expected)
        rating[g.home_team] += change
        rating[g.away_team] -= change
    return np.array(diffs)


def tune_elo(train):  # grid search on log loss
    best = None
    for k in [10, 15, 20, 25, 30, 40]:
        for h in [40, 60, 80, 100, 120]:
            p = 1 / (1 + 10 ** (-elo_diff(train, k, h) / 400))
            loss = log_loss(train["home_win"], p)
            if best is None or loss < best[0]:
                best = (loss, k, h)
    return best[1], best[2]


def team_form(team_games):
    tg = team_games.sort_values(["date", "gamecode"]).copy()
    groups = tg.groupby(["team", "season"])
    for s in FORM_STATS:
        tg["form_" + s] = groups[s].transform(  # shift(1): nothing from the game itself
            lambda v: v.shift(1).rolling(FORM_WINDOW, min_periods=FORM_MIN_GAMES).mean())

    last_season = tg.groupby(["team", "season"])[FORM_STATS].mean().reset_index()  # fallback: last season's average
    last_season["season"] += 1
    last_season.columns = ["team", "season"] + ["prev_" + s for s in FORM_STATS]
    tg = tg.merge(last_season, on=["team", "season"], how="left")
    for s in FORM_STATS:
        tg["form_" + s] = tg["form_" + s].fillna(tg["prev_" + s])
    return tg[["season", "gamecode", "team"] + ["form_" + s for s in FORM_STATS]]


def build_dataset():
    games = pd.read_csv(PROCESSED / "games.csv", parse_dates=["date"])
    team_games = pd.read_csv(PROCESSED / "team_games.csv", parse_dates=["date"])
    games = games.sort_values(["date", "gamecode"]).reset_index(drop=True)

    k, h = tune_elo(games[games["season"].isin(TRAIN_SEASONS)])
    games["elo_diff"] = elo_diff(games, k, h)
    games["home_court"] = (~games["neutral"]).astype(int)

    form = team_form(team_games)
    for side in ["home", "away"]:
        renamed = form.rename(columns={"team": side + "_team"})
        renamed.columns = [c.replace("form_", side + "_") for c in renamed.columns]
        games = games.merge(renamed, on=["season", "gamecode", side + "_team"], how="left")

    train_rows = team_games[team_games["season"].isin(TRAIN_SEASONS)]  # for new clubs
    features = ["elo_diff", "home_court"]
    for s in FORM_STATS:
        league_avg = train_rows[s].mean()
        games["diff_" + s] = games["home_" + s].fillna(league_avg) - games["away_" + s].fillna(league_avg)
        features.append("diff_" + s)

    games = games[games["phase"] != "Final Four"].reset_index(drop=True)
    return games, features, {"elo_k": k, "elo_home_advantage": h}


def pick_settings(games, features):
    fit = games[games["season"].isin([2021, 2022, 2023])]  # inner split: 2021-23 -> 2024
    check = games[games["season"] == 2024]

    best_c = None
    for c in [0.01, 0.1, 1, 10]:
        model = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=2000))
        model.fit(fit[features], fit["home_win"])
        loss = log_loss(check["home_win"], model.predict_proba(check[features])[:, 1])
        if best_c is None or loss < best_c[0]:
            best_c = (loss, c)

    best_gb = None
    for n_trees in [100, 150, 300]:
        for depth in [1, 2, 3]:
            model = GradientBoostingClassifier(n_estimators=n_trees, max_depth=depth, learning_rate=0.03,
                                               subsample=0.8, random_state=42)
            model.fit(fit[features], fit["home_win"])
            loss = log_loss(check["home_win"], model.predict_proba(check[features])[:, 1])
            if best_gb is None or loss < best_gb[0]:
                best_gb = (loss, n_trees, depth)

    print(f"chosen on 2024: logistic C = {best_c[1]}, boosting {best_gb[1]} trees of depth {best_gb[2]}")
    return {"logistic_C": best_c[1], "boosting_trees": best_gb[1], "boosting_depth": best_gb[2]}


def scores(y, p):
    return {"accuracy": accuracy_score(y, p > 0.5), "log_loss": log_loss(y, p),
            "brier": brier_score_loss(y, p), "auc": roc_auc_score(y, p) if p.std() > 0 else 0.5}


def per_game_log_loss(y, p):
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def compare_with_baseline(y, p, p_base, boot):
    right = (p > 0.5) == y
    base_right = (p_base > 0.5) == y
    only_model = int((right & ~base_right).sum())
    only_base = int((~right & base_right).sum())
    mcnemar = stats.binomtest(only_model, only_model + only_base, 0.5, alternative="greater").pvalue  # exact McNemar, one-sided

    gain = per_game_log_loss(y, p_base) - per_game_log_loss(y, p)  # > 0 means model is better
    boot_gain = gain[boot].mean(axis=1)
    return {
        "accuracy_gain_vs_baseline": right.mean() - base_right.mean(),
        "accuracy_gain_ci95": np.percentile(right[boot].mean(axis=1) - base_right[boot].mean(axis=1), [2.5, 97.5]).tolist(),
        "mcnemar_p_value_one_sided": mcnemar,
        "discordant_model_right_baseline_right": [only_model, only_base],
        "log_loss_improvement": gain.mean(),
        "log_loss_improvement_ci95": np.percentile(boot_gain, [2.5, 97.5]).tolist(),
        "log_loss_improvement_bootstrap_p": (boot_gain <= 0).mean(),
        "log_loss_improvement_paired_t_p": stats.ttest_1samp(gain, 0, alternative="greater").pvalue,
    }


def main():
    games, features, elo_params = build_dataset()
    settings = pick_settings(games, features)

    train = games[games["season"].isin(TRAIN_SEASONS)]
    test = games[games["season"].isin(TEST_SEASONS)]
    y_train = train["home_win"].to_numpy()
    y = test["home_win"].to_numpy()
    print(f"train {len(train)} games, test {len(test)} games, Elo settings {elo_params}")

    elo_model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    elo_model.fit(train[["elo_diff", "home_court"]], y_train)

    logistic = make_pipeline(StandardScaler(), LogisticRegression(C=settings["logistic_C"], max_iter=2000))
    logistic.fit(train[features], y_train)

    boosting = GradientBoostingClassifier(n_estimators=settings["boosting_trees"], max_depth=settings["boosting_depth"],
                                          learning_rate=0.03, subsample=0.8, random_state=42)
    boosting.fit(train[features], y_train)

    probs = {
        "Baseline: home team always wins": np.full(len(y), y_train.mean()),
        "Elo only": elo_model.predict_proba(test[["elo_diff", "home_court"]])[:, 1],
        "Logistic regression (Elo + form)": logistic.predict_proba(test[features])[:, 1],
        "Gradient boosting (Elo + form)": boosting.predict_proba(test[features])[:, 1],
    }

    rng = np.random.default_rng(42)
    boot = rng.integers(0, len(y), (5000, len(y)))  # bootstrap samples of test games

    metrics = {}
    for name, p in probs.items():
        metrics[name] = scores(y, p)
        right = (p > 0.5) == y
        metrics[name]["accuracy_ci95"] = np.percentile(right[boot].mean(axis=1), [2.5, 97.5]).tolist()
        for season in TEST_SEASONS:
            in_season = (test["season"] == season).to_numpy()
            metrics[name][f"log_loss_{season}"] = log_loss(y[in_season], p[in_season])
        if not name.startswith("Baseline"):
            metrics[name].update(compare_with_baseline(y, p, probs["Baseline: home team always wins"], boot))

    table = pd.DataFrame(metrics).T
    print(table[["accuracy", "log_loss", "brier", "auc", "log_loss_2025", "log_loss_2026"]].astype(float).round(4).to_string())
    for name, m in metrics.items():
        if "mcnemar_p_value_one_sided" in m:
            print(f"{name}: accuracy {m['accuracy_gain_vs_baseline']:+.3f} (McNemar one-sided p = "
                  f"{m['mcnemar_p_value_one_sided']:.3f}), log loss {m['log_loss_improvement']:+.4f} "
                  f"(bootstrap p = {m['log_loss_improvement_bootstrap_p']:.4f}, "
                  f"t-test p = {m['log_loss_improvement_paired_t_p']:.4f})")

    coefs = dict(zip(features, logistic[-1].coef_[0]))
    coefs = dict(sorted(coefs.items(), key=lambda kv: -abs(kv[1])))
    results = {"train_games": len(train), "test_games": len(test), "train_home_win_rate": y_train.mean(),
               "test_home_win_rate": y.mean(), **elo_params, "settings_chosen_on_2024": settings,
               "metrics": metrics, "logistic_standardised_coefficients": coefs}
    save_results("h3_prediction.json", results)

    plot_accuracy(metrics, len(test))
    plot_calibration(probs["Elo only"], y)


def plot_accuracy(metrics, n_test):
    names = list(metrics)
    baseline = metrics[names[0]]["accuracy"]  # first entry is the home-team baseline
    models = names[1:]
    acc = np.array([metrics[n]["accuracy"] for n in models])
    ci = np.array([metrics[n]["accuracy_ci95"] for n in models])
    fig, ax = plt.subplots(figsize=(6.5, 2.6))
    ypos = np.arange(len(models))[::-1]
    ax.hlines(ypos, ci[:, 0], ci[:, 1], color=BLUE, lw=1.5)
    ax.plot(acc, ypos, "o", color=BLUE)
    ax.axvline(baseline, color=GREY, ls="--", lw=1)
    ax.text(baseline, ypos.max() + 0.55, f"always pick home team ({baseline:.1%})",
            color=MUTED, fontsize=8.5, ha="center")
    ax.set_yticks(ypos, models)
    ax.set_ylim(-0.6, ypos.max() + 0.9)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_xlabel(f"Accuracy on {n_test} test games (with 95% CI)")
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ax.set_title("Prediction accuracy on the test seasons")
    save(fig, "h3_model_accuracy.png")


def plot_calibration(p, y):
    bins = pd.qcut(p, 8, duplicates="drop")
    cal = pd.DataFrame({"p": p, "y": y}).groupby(bins, observed=True).agg(p=("p", "mean"), y=("y", "mean"))
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    ax.plot([0.3, 0.9], [0.3, 0.9], color=GREY, lw=1, ls="--", label="Perfect calibration")
    ax.plot(cal["p"], cal["y"], "-o", color=BLUE, label="Elo model")
    ax.set_xlim(0.3, 0.9)
    ax.set_ylim(0.3, 0.9)
    ax.set_xlabel("Predicted home win probability")
    ax.set_ylabel("Actual home win rate")
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.grid(axis="x")
    ax.legend(loc="upper left")
    ax.set_title("Calibration of the Elo model (test games)")
    save(fig, "h3_calibration.png")


if __name__ == "__main__":
    main()
