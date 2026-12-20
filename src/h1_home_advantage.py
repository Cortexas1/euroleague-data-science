import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from plotstyle import BLUE, GREY, MUTED, ORANGE, PROCESSED, save, save_results, season_label, wilson_ci

MIN_GAMES = 30  # fewer games -> small-sample group


def strength_adjusted_hca(games):
    home_ts = games["home_team"] + "_" + games["season"].astype(str)
    away_ts = games["away_team"] + "_" + games["season"].astype(str)
    X = pd.get_dummies(home_ts, dtype=float).sub(pd.get_dummies(away_ts, dtype=float), fill_value=0)  # +1 home team-season, -1 away
    first_of_season = pd.Series(X.columns).groupby(pd.Series(X.columns).str[-4:]).first()  # drop one per season
    X = X.drop(columns=first_of_season.tolist())
    X = sm.add_constant(X)

    ols = sm.OLS(games["margin"], X).fit()
    logit = sm.Logit(games["home_win"], X).fit(disp=False)
    hca_logit = logit.params["const"]
    return {
        "hca_points": ols.params["const"],
        "hca_points_ci95": ols.conf_int().loc["const"].tolist(),
        "hca_logit": hca_logit,
        "hca_logit_se": logit.bse["const"],
        "equal_teams_home_win_prob": 1 / (1 + np.exp(-hca_logit)),
    }


def main():
    games = pd.read_csv(PROCESSED / "games.csv")
    team_games = pd.read_csv(PROCESSED / "team_games.csv")
    real = games[~games["neutral"]]  # games in the home team's own arena

    n = len(real)
    wins = int(real["home_win"].sum())
    test = stats.binomtest(wins, n, p=0.5, alternative="greater")
    lo, hi = wilson_ci(wins, n)
    print(f"Home teams won {wins} of {n} games = {wins / n:.3f}, 95% CI [{lo:.3f}, {hi:.3f}], p = {test.pvalue:.2e}")

    t = stats.ttest_1samp(real["margin"], 0, alternative="greater")
    clusters = real["home_team"] + real["season"].astype(str)
    clustered = sm.OLS(real["margin"], np.ones(n)).fit(cov_type="cluster", cov_kwds={"groups": clusters})  # clustered SEs
    print(f"Mean home margin {real['margin'].mean():+.2f} points "
          f"(SE {real["margin"].sem():.2f}, clustered SE {clustered.bse.iloc[0]:.2f})")

    by_season = real.groupby("season")["home_win"].agg(["sum", "count"])
    by_season["rate"] = by_season["sum"] / by_season["count"]
    by_season["lo"] = [wilson_ci(s, c)[0] for s, c in zip(by_season["sum"], by_season["count"])]
    by_season["hi"] = [wilson_ci(s, c)[1] for s, c in zip(by_season["sum"], by_season["count"])]
    by_season["p_value"] = [stats.binomtest(int(s), int(c), 0.5, alternative="greater").pvalue
                            for s, c in zip(by_season["sum"], by_season["count"])]
    by_season["mean_margin"] = real.groupby("season")["margin"].mean()
    print(by_season)

    trend = stats.linregress(by_season.index, by_season["mean_margin"])  # is home advantage shrinking?
    print(f"Home margin trend: {trend.slope:+.2f} points per season, p = {trend.pvalue:.3f}")

    regular = real[real["phase"] == "Regular Season"]["home_win"]  # in playoffs the better team has home court
    playoffs = real[real["phase"] != "Regular Season"]["home_win"]

    adjusted = strength_adjusted_hca(real)  # two equally strong teams
    print(f"Strength-adjusted home advantage: {adjusted['hca_points']:.2f} points, "
          f"equal teams -> home wins {adjusted['equal_teams_home_win_prob']:.1%}")

    tg = team_games[~team_games["neutral"]]  # same opponents home and away
    by_team = tg.groupby(["team", "home"])["win"].agg(["mean", "count"]).unstack("home")
    by_team.columns = ["away_rate", "home_rate", "away_n", "home_n"]
    by_team["advantage"] = by_team["home_rate"] - by_team["away_rate"]
    enough = (by_team["home_n"] >= MIN_GAMES) & (by_team["away_n"] >= MIN_GAMES)
    few_games = by_team[~enough].sort_values("advantage")
    by_team = by_team[enough].sort_values("advantage")
    print(by_team.round(3))

    abroad = team_games[team_games["neutral"] & (team_games["home"] == 1)  # Israeli clubs abroad, no Final Four
                        & team_games["team"].isin(["TEL", "HTA"]) & (team_games["phase"] != "Final Four")]
    abroad = abroad.groupby("team")["win"].agg(rate="mean", n="count")

    results = {
        "games_used": n,
        "neutral_games_excluded": int(games["neutral"].sum()),
        "home_wins": wins,
        "home_win_rate": wins / n,
        "ci95": [lo, hi],
        "binomial_p_value": test.pvalue,
        "mean_home_margin": real["margin"].mean(),
        "margin_t_p_value": t.pvalue,
        "margin_se": real["margin"].sem(),
        "margin_se_clustered_by_team_season": clustered.bse.iloc[0],
        "all_games_rate_incl_neutral": games["home_win"].mean(),
        "regular_season_rate": regular.mean(), "regular_season_games": len(regular),
        "playoff_rate": playoffs.mean(), "playoff_games": len(playoffs),
        "strength_adjusted": adjusted,
        "margin_trend_points_per_season": trend.slope,
        "margin_trend_p_value": trend.pvalue,
        "by_season": by_season.to_dict("index"),
        "by_team": by_team.round(3).to_dict("index"),
        "teams_with_positive_advantage": int((by_team["advantage"] > 0).sum()),
        "teams_in_chart": len(by_team),
        "by_team_fewer_than_min_games": few_games.round(3).to_dict("index"),
        "israeli_clubs_home_games_abroad": abroad.round(3).to_dict("index"),
    }
    save_results("h1_home_advantage.json", results)

    plot_by_season(by_season)
    plot_margin_by_season(by_season)
    plot_by_team(by_team)


def plot_by_season(by_season):
    labels = [season_label(s) for s in by_season.index]
    if by_season["count"].iloc[-1] < 0.5 * by_season["count"].median():
        labels[-1] += "*"  # season still in progress
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    x = range(len(by_season))
    err = [by_season["rate"] - by_season["lo"], by_season["hi"] - by_season["rate"]]
    ax.errorbar(x, by_season["rate"], yerr=err, fmt="o", color=BLUE, lw=1.2, capsize=3)
    ax.axhline(0.5, color=GREY, lw=1, ls="--")
    ax.text(-0.4, 0.505, "50% (no home advantage)", color=MUTED, fontsize=8.5, va="bottom")
    ax.set_xticks(list(x), labels)
    ax.set_ylim(0.4, 0.75)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_ylabel("Home win rate")
    ax.set_title("Home win rate by season, with 95% confidence intervals")
    if labels[-1].endswith("*"):
        fig.text(0.01, -0.02, "* season in progress", color=MUTED, fontsize=8)
    save(fig, "h1_home_win_rate_by_season.png")


def plot_margin_by_season(by_season):
    labels = [season_label(s) for s in by_season.index]
    if by_season["count"].iloc[-1] < 0.5 * by_season["count"].median():
        labels[-1] += "*"
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    x = range(len(by_season))
    ax.plot(x, by_season["mean_margin"], "-o", color=BLUE)
    for xi, m in zip(x, by_season["mean_margin"]):
        ax.text(xi, m + 0.25, f"{m:+.1f}", ha="center", fontsize=9)
    ax.axhline(0, color=GREY, lw=1)
    ax.set_xticks(list(x), labels)
    ax.set_ylim(0, max(by_season["mean_margin"]) + 1.5)
    ax.set_ylabel("Points")
    ax.set_title("Average home team margin by season")
    if labels[-1].endswith("*"):
        fig.text(0.01, -0.02, "* season in progress", color=MUTED, fontsize=8)
    save(fig, "h1_home_margin_by_season.png")


def plot_by_team(by_team):
    fig, ax = plt.subplots(figsize=(6.5, 0.28 * len(by_team) + 1.2))
    y = range(len(by_team))
    ax.hlines(y, by_team["away_rate"], by_team["home_rate"], color="#cfcfcf", lw=2, zorder=1)
    ax.scatter(by_team["away_rate"], y, color=ORANGE, s=30, zorder=2, label="Away")
    ax.scatter(by_team["home_rate"], y, color=BLUE, s=30, zorder=2, label="Home")
    ax.set_yticks(list(y), by_team.index)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_xlabel("Win rate")
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    ax.set_title(f"Home and away win rate by club ({MIN_GAMES}+ games each)")
    save(fig, "h1_home_vs_away_by_team.png")


if __name__ == "__main__":
    main()
