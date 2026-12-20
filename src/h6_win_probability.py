import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss

from plotstyle import BLUE, GREY, INK, MUTED, PROCESSED, ROOT, save, save_results, wilson_ci

TRAIN_SEASONS = [2021, 2022, 2023, 2024]
TEST_SEASONS = [2025, 2026]
MINUTES = np.arange(1, 40)


def score_every_minute():
    pbp = pd.read_csv(ROOT / "data" / "combined" / "play_by_play.csv", low_memory=False,
                      usecols=["Season", "Gamecode", "TRUE_NUMBEROFPLAY", "PERIOD", "MARKERTIME",
                               "POINTS_A", "POINTS_B"])
    pbp = pbp[pbp["PERIOD"] <= 4]  # regulation only
    pbp = pbp.sort_values(["Season", "Gamecode", "TRUE_NUMBEROFPLAY"])  # play order

    game = pbp.groupby(["Season", "Gamecode"])
    pbp[["POINTS_A", "POINTS_B"]] = game[["POINTS_A", "POINTS_B"]].ffill().fillna(0)  # score only on scoring plays
    pbp["lead"] = pbp["POINTS_A"] - pbp["POINTS_B"]  # team A is the home team

    clock = pbp["MARKERTIME"].str.split(":", expand=True).astype(float)  # time left in the period
    pbp["elapsed"] = (pbp["PERIOD"] - 1) * 600 + 600 - (clock[0] * 60 + clock[1])
    pbp["elapsed"] = game["elapsed"].ffill().fillna(0)  # some clock stamps are wrong, trust the play order
    pbp["elapsed"] = pbp["elapsed"].clip((pbp["PERIOD"] - 1) * 600, pbp["PERIOD"] * 600)
    pbp["elapsed"] = pbp.groupby(["Season", "Gamecode"])["elapsed"].cummax()

    rows = []
    for (season, code), g in pbp.groupby(["Season", "Gamecode"]):
        pos = np.searchsorted(g["elapsed"].to_numpy(), MINUTES * 60, side="right") - 1  # last play of each minute
        lead = np.where(pos >= 0, g["lead"].to_numpy()[np.clip(pos, 0, None)], 0)
        rows.append(pd.DataFrame({"season": season, "gamecode": code, "minute": MINUTES, "lead": lead}))
    states = pd.concat(rows, ignore_index=True)

    games = pd.read_csv(PROCESSED / "games.csv")[["season", "gamecode", "home_win", "margin"]]
    states = states.merge(games, on=["season", "gamecode"])
    states["r"] = 1 - states["minute"] / 40
    states["lead_x_r"] = states["lead"] * states["r"]
    states["x_lead"] = states["lead"] / np.sqrt(states["r"])
    states["x_time"] = np.sqrt(states["r"])
    states["game_id"] = states["season"] * 1000 + states["gamecode"]
    return states


def check_quarter_scores(states):
    q = pd.read_csv(ROOT / "data" / "combined" / "game_metadata.csv")  # quarter scores are running totals
    lead_q = {10: q["ScoreQuarter1A"] - q["ScoreQuarter1B"],
              20: q["ScoreQuarter2A"] - q["ScoreQuarter2B"],
              30: q["ScoreQuarter3A"] - q["ScoreQuarter3B"]}
    wrong = 0
    for minute, official in lead_q.items():
        official = pd.DataFrame({"season": q["Season"], "gamecode": q["Gamecode"], "official": official})
        mine = states[states["minute"] == minute].merge(official, on=["season", "gamecode"])
        wrong += int((mine["lead"] != mine["official"]).sum())
    return wrong


def half_time_test(states):
    half = states[(states["minute"] == 20) & (states["lead"] != 0)].copy()
    half["leader_won"] = ((half["lead"] > 0) == (half["home_win"] == 1)).astype(int)
    n = len(half)
    k = int(half["leader_won"].sum())
    result = {"games_with_a_half_time_leader": n,
              "tied_at_half_time": int(((states["minute"] == 20) & (states["lead"] == 0)).sum()),
              "leader_won": k, "rate": k / n, "ci95": list(wilson_ci(k, n)),
              "p_value_vs_75pct": stats.binomtest(k, n, 0.75, alternative="greater").pvalue,
              "p_value_vs_50pct": stats.binomtest(k, n, 0.5, alternative="greater").pvalue}

    half["lead_bin"] = pd.cut(half["lead"].abs(), bins=[0, 3, 6, 10, 15, 100],
                              labels=["1-3", "4-6", "7-10", "11-15", "16+"])
    by_lead = half.groupby("lead_bin", observed=True)["leader_won"].agg(["sum", "count"])
    by_lead["rate"] = by_lead["sum"] / by_lead["count"]
    by_lead["lo"] = [wilson_ci(s, c)[0] for s, c in zip(by_lead["sum"], by_lead["count"])]
    by_lead["hi"] = [wilson_ci(s, c)[1] for s, c in zip(by_lead["sum"], by_lead["count"])]
    result["by_lead"] = by_lead.round(4).to_dict("index")

    for name, minute in [("Q1", 10), ("Q2", 20), ("Q3", 30)]:
        s = states[(states["minute"] == minute) & (states["lead"] != 0)]
        won = (s["lead"] > 0) == (s["home_win"] == 1)
        result.setdefault("leader_win_rate_by_quarter", {})[name] = {"n": len(s), "rate": won.mean()}
    return result, by_lead


def main():
    states = score_every_minute()
    print("quarter-end leads that differ from the official quarter scores:", check_quarter_scores(states))
    train = states[states["season"].isin(TRAIN_SEASONS)]
    test = states[states["season"].isin(TEST_SEASONS)]
    y = test["home_win"].to_numpy()

    h6a, by_lead = half_time_test(states)  # H6a
    print(f"H6a: half-time leader won {h6a['leader_won']}/{h6a['games_with_a_half_time_leader']} = {h6a['rate']:.3f}, "
          f"CI {np.round(h6a['ci95'], 3)}, p(>75%) = {h6a['p_value_vs_75pct']:.3f}")

    X = sm.add_constant(train[["lead", "lead_x_r"]])  # H6b: lead x time-left interaction
    interaction = sm.Logit(train["home_win"], X).fit(disp=False, cov_type="cluster",
                                                      cov_kwds={"groups": train["game_id"]})
    b2 = interaction.params["lead_x_r"]
    print(interaction.summary().tables[1])

    per_minute = {}  # Stern check: coef * sqrt(r) should stay constant
    for m in [5, 10, 15, 20, 25, 30, 35, 38, 39]:
        s = train[train["minute"] == m]
        coef = LogisticRegression().fit(s[["lead"]], s["home_win"]).coef_[0][0]
        per_minute[m] = {"lead_coef": coef, "lead_coef_times_sqrt_r": coef * np.sqrt(1 - m / 40)}
    print("lead coefficient x sqrt(r) by minute:",
          {m: round(v["lead_coef_times_sqrt_r"], 3) for m, v in per_minute.items()})

    lead_only = LogisticRegression().fit(train[["lead"]], train["home_win"])  # models compared on the test seasons
    with_interaction = LogisticRegression().fit(train[["lead", "lead_x_r"]], train["home_win"])
    stern = LogisticRegression(fit_intercept=False).fit(train[["x_lead", "x_time"]], train["home_win"])
    c1, c2 = stern.coef_[0]

    probs = {
        "Constant (home win rate)": np.full(len(test), train.drop_duplicates("game_id")["home_win"].mean()),
        "Lead only": lead_only.predict_proba(test[["lead"]])[:, 1],
        "Lead + lead x time left": with_interaction.predict_proba(test[["lead", "lead_x_r"]])[:, 1],
        "Stern form": stern.predict_proba(test[["x_lead", "x_time"]])[:, 1],
    }
    metrics = {name: {"accuracy": accuracy_score(y, p > 0.5), "log_loss": log_loss(y, p),
                      "brier": brier_score_loss(y, p)} for name, p in probs.items()}
    print(pd.DataFrame(metrics).T.round(4).to_string())

    def ll(p):  # does the time term help? bootstrap over games
        return -(y * np.log(p) + (1 - y) * np.log(1 - p))

    diff = pd.Series(ll(probs["Lead only"]) - ll(probs["Stern form"])).groupby(test["game_id"].to_numpy()).sum()
    rng = np.random.default_rng(42)
    idx = rng.integers(0, len(diff), (5000, len(diff)))
    boot = diff.to_numpy()[idx].sum(axis=1) / len(test)
    time_test = {"log_loss_gain_vs_lead_only": diff.sum() / len(test),
                 "ci95": np.percentile(boot, [2.5, 97.5]).tolist(),
                 "bootstrap_samples_without_gain": int((boot <= 0).sum()), "bootstrap_samples": len(boot)}
    print("time term:", time_test)

    by_minute = pd.DataFrame({"minute": test["minute"].to_numpy(),
                              "ok": (probs["Stern form"] > 0.5) == y}).groupby("minute")["ok"].mean()

    def win_prob(lead, minutes_left):
        r = minutes_left / 40
        return 1 / (1 + np.exp(-(c1 * lead / np.sqrt(r) + c2 * np.sqrt(r))))

    examples = {f"lead {l:+d}, {m} min left": win_prob(l, m) for l in [0, 5, 8, 10, -5] for m in [30, 20, 10, 5, 2]}
    lead_90 = {}  # solve c1*l/sqrt(r) + c2*sqrt(r) = ln(9)
    for m in [30, 20, 10, 5, 2]:
        r = m / 40
        lead_90[f"{m} min left"] = {"home_team": (np.log(9) * np.sqrt(r) - c2 * r) / c1,
                                    "away_team": (np.log(9) * np.sqrt(r) + c2 * r) / c1}
    print("lead needed for 90%:", {k: {s: round(v, 1) for s, v in d.items()} for k, d in lead_90.items()})

    implied = {"model_sd_of_final_margin": np.pi / (np.sqrt(3) * c1),  # model overshoots the real values
               "actual_sd_of_final_margin": states.drop_duplicates("game_id")["margin"].std(),
               "model_home_edge_points": c2 / c1,
               "actual_mean_home_margin": states.drop_duplicates("game_id")["margin"].mean()}
    print(implied)

    results = {"games": int(states["game_id"].nunique()), "observations": len(states),
               "train_observations": len(train), "test_observations": len(test), "h6a": h6a,
               "h6b_interaction_model": {"coefficients": interaction.params.to_dict(),
                                         "clustered_se": interaction.bse.to_dict(),
                                         "lead_x_r_z": b2 / interaction.bse["lead_x_r"],
                                         "lead_x_r_p_one_sided": interaction.pvalues["lead_x_r"] / 2 if b2 < 0 else 1.0},
               "lead_only_by_minute": per_minute,
               "stern_coefficients": {"lead_over_sqrt_r": c1, "sqrt_r": c2},
               "metrics": metrics, "time_term_test": time_test, "model_vs_actual": implied,
               "accuracy_by_minute": {int(m): v for m, v in by_minute.items() if m in (5, 10, 20, 30, 35, 39)},
               "example_probabilities": examples, "lead_needed_for_90pct": lead_90}
    save_results("h6_win_probability.json", results)

    plot_half_time(by_lead, h6a["rate"])
    plot_curves(win_prob, test)
    plot_accuracy_by_minute(by_minute, metrics["Constant (home win rate)"]["accuracy"])


def plot_half_time(by_lead, rate):
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    x = np.arange(len(by_lead))
    err = [by_lead["rate"] - by_lead["lo"], by_lead["hi"] - by_lead["rate"]]
    ax.bar(x, by_lead["rate"], width=0.6, color=BLUE)
    ax.errorbar(x, by_lead["rate"], yerr=err, fmt="none", ecolor=INK, lw=1, capsize=3)
    for xi, (r, hi) in enumerate(zip(by_lead["rate"], by_lead["hi"])):
        ax.text(xi, hi + 0.02, f"{r:.0%}", ha="center", fontsize=9)
    ax.set_xticks(x, by_lead.index)
    ax.set_ylim(0, 1.05)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_xlabel("Lead at half-time (points)")
    ax.set_ylabel("Games won by the leader")
    ax.set_title(f"Win rate of the half-time leader by size of lead (overall {rate:.0%})")
    save(fig, "h6_half_time_lead.png")


def plot_curves(win_prob, test):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    leads = np.linspace(-20, 20, 201)
    shades = {30: "#9ecae1", 10: "#4292c6", 2: "#08306b"}  # lighter = more time left
    for m, col in shades.items():
        ax.plot(leads, win_prob(leads, m), color=col, label=f"{m} min left")
    ax.axhline(0.5, color=GREY, lw=1, ls="--")
    ax.axvline(0, color=GREY, lw=1, ls="--")
    ax.set_xlabel("Home team's lead (points)")
    ax.set_ylabel("Home win probability")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.grid(axis="x")
    ax.legend(loc="upper left")
    ax.set_title("Model win probability by lead and time remaining")
    save(fig, "h6_win_probability_curves.png")


def plot_accuracy_by_minute(by_minute, baseline):
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.plot(by_minute.index, by_minute, color=BLUE)
    ax.axhline(baseline, color=GREY, lw=1, ls="--")
    ax.text(39.5, baseline + 0.01, "always pick the home team", ha="right", color=MUTED, fontsize=8.5)
    ax.set_xticks([0, 10, 20, 30, 40], ["start", "end Q1", "half-time", "end Q3", "end"])
    ax.set_xlim(0, 40)
    ax.set_ylim(0.5, 1)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_ylabel("Winner predicted correctly")
    ax.set_title("Model accuracy by game minute (test seasons)")
    save(fig, "h6_accuracy_by_minute.png")


if __name__ == "__main__":
    main()
