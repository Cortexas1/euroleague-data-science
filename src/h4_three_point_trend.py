from itertools import permutations

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

from plotstyle import (BLUE, GREEN, GREY, MUTED, ORANGE, PROCESSED, draw_half_court, save, save_results,
                       season_label, wilson_ci)


def season_trend(share):
    seasons = np.array(share.index, dtype=float)
    values = share.to_numpy()
    fit = stats.linregress(seasons, values)
    p_t = fit.pvalue / 2 if fit.slope > 0 else 1 - fit.pvalue / 2

    slopes = [stats.linregress(seasons, np.array(order)).slope for order in permutations(values)]  # all 720 orderings
    slopes = np.array(slopes)
    p_perm = np.mean(slopes >= fit.slope - 1e-12)
    p_perm_down = np.mean(slopes <= fit.slope + 1e-12)  # same test, for a falling share

    return {"seasons": len(values), "slope_pp_per_season": 100 * fit.slope,
            "se_pp": 100 * fit.stderr, "p_value_one_sided": p_t, "p_value_permutation": p_perm,
            "p_value_permutation_decrease": p_perm_down}


def team_game_trend(tg):  # old version, p-value too optimistic
    df = tg.assign(t=tg["season"] - tg["season"].min(), game_id=tg["season"] * 1000 + tg["gamecode"])
    fit = smf.ols("fg3_share ~ t", df).fit(cov_type="cluster", cov_kwds={"groups": df["game_id"]})
    return {"n_team_games": len(df), "slope_pp_per_season": 100 * fit.params["t"],
            "p_value_one_sided": fit.pvalues["t"] / 2}


def share_by_season(tg):
    totals = tg.groupby("season")[["fg3a", "fga"]].sum()
    return totals["fg3a"] / totals["fga"]


def shot_zone(shots):
    zone = pd.Series("three", index=shots.index)
    two = shots["is_three"] == 0
    zone[two & (shots["dist_m"] < 2)] = "rim (<2 m)"
    zone[two & (shots["dist_m"] >= 2) & (shots["dist_m"] < 4)] = "short two (2-4 m)"
    zone[two & (shots["dist_m"] >= 4)] = "mid-range (4 m to the line)"
    return zone


def main():
    tg = pd.read_csv(PROCESSED / "team_games.csv")
    shots = pd.read_csv(PROCESSED / "shots.csv")

    by_season = tg.groupby("season")[["fg3a", "fga", "fg3m"]].sum()
    by_season["share"] = by_season["fg3a"] / by_season["fga"]
    by_season["lo"] = [wilson_ci(a, n)[0] for a, n in zip(by_season["fg3a"], by_season["fga"])]
    by_season["hi"] = [wilson_ci(a, n)[1] for a, n in zip(by_season["fg3a"], by_season["fga"])]
    by_season["fg3_pct"] = by_season["fg3m"] / by_season["fg3a"]
    by_season["fg3a_per_team_game"] = by_season["fg3a"] / tg.groupby("season").size()
    print(by_season.round(4))

    tests = {
        "all_seasons": season_trend(by_season["share"]),
        "full_seasons_only_2021_2025": season_trend(share_by_season(tg[tg["season"] <= 2025])),
        "first_11_rounds_of_each_season": season_trend(share_by_season(tg[tg["round"] <= 11])),
        "excluding_first_season_2022_2026": season_trend(share_by_season(tg[tg["season"] >= 2022])),
    }
    for name, t in tests.items():
        print(f"{name}: slope {t['slope_pp_per_season']:+.2f} pp/season, one-sided p = {t['p_value_one_sided']:.3f}, "
              f"permutation p = {t['p_value_permutation']:.3f}")
    old = team_game_trend(tg)
    print("team-game version (too optimistic):", old)

    change = by_season["share"].diff().dropna()
    print("year-on-year change (pp):", (100 * change).round(2).to_dict())

    shots["zone"] = shot_zone(shots)  # rim / short two / mid-range / three
    shots["points"] = shots["made"] * np.where(shots["is_three"] == 1, 3, 2)
    zone_share = pd.crosstab(shots["season"], shots["zone"], normalize="index")
    points_per_shot = shots.groupby("zone")["points"].mean()
    print(zone_share.round(3))
    print("points per shot:", points_per_shot.round(2).to_dict())
    zone_trends = {z: season_trend(zone_share[z]) for z in zone_share.columns}
    for z, t in zone_trends.items():
        print(f"  {z}: {t['slope_pp_per_season']:+.2f} pp/season, permutation p (up) = "
              f"{t['p_value_permutation']:.3f}, p (down) = {t['p_value_permutation_decrease']:.3f}")

    results = {
        "by_season": by_season.round(4).to_dict("index"),
        "trend_tests": tests,
        "team_game_regression_for_comparison": old,
        "year_on_year_change_pp": (100 * change).round(2).to_dict(),
        "seasons_with_increase": int((change > 0).sum()),
        "season_changes": len(change),
        "zone_share_by_season": zone_share.round(4).to_dict("index"),
        "points_per_shot_by_zone": points_per_shot.to_dict(),
        "zone_trends": zone_trends,
    }
    save_results("h4_three_point_trend.json", results)

    plot_share_by_season(by_season)
    plot_zone_shares(zone_share)
    plot_shot_maps(shots, by_season)


def plot_share_by_season(by_season):
    labels = [season_label(s) for s in by_season.index]
    if by_season.index[-1] == 2026:
        labels[-1] += "*"  # season still in progress
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    x = np.arange(len(by_season))
    err = [by_season["share"] - by_season["lo"], by_season["hi"] - by_season["share"]]
    ax.errorbar(x, by_season["share"], yerr=err, fmt="-o", color=BLUE, lw=1.5, elinewidth=1.2, capsize=3)
    ax.set_xticks(x, labels)
    ax.set_ylim(0.38, 0.43)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_ylabel("Share of shots that are threes")
    ax.set_title("Three-point share of field-goal attempts by season (95% CI)")
    if labels[-1].endswith("*"):
        fig.text(0.01, -0.02, "* season in progress", color=MUTED, fontsize=8)
    save(fig, "h4_three_point_share_by_season.png")


def plot_zone_shares(zone_share):
    labels = [season_label(s) for s in zone_share.index]
    if zone_share.index[-1] == 2026:
        labels[-1] += "*"
    colors = {"three": BLUE, "rim (<2 m)": ORANGE, "short two (2-4 m)": GREEN, "mid-range (4 m to the line)": GREY}
    x = np.arange(len(zone_share))
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    for zone, col in colors.items():
        ax.plot(x, zone_share[zone], "-o", color=col, ms=4)
        ax.text(x[-1] + 0.15, zone_share[zone].iloc[-1], zone.capitalize(), va="center", fontsize=9)
    ax.set_xticks(x, labels)
    ax.set_xlim(-0.3, len(x) + 0.9)
    ax.set_ylim(0, 0.45)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_ylabel("Share of all shots")
    ax.set_title("Where shots are taken from, by season")
    if labels[-1].endswith("*"):
        fig.text(0.01, -0.02, "* season in progress", color=MUTED, fontsize=8)
    save(fig, "h4_shot_zones_by_season.png")


def plot_shot_maps(shots, by_season):
    extent = (-7.5, 7.5, -1.575, 12.425)
    norm = LogNorm(vmin=1, vmax=1000)  # same colour scale on both courts
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.4))
    for ax, season in zip(axes, [2021, 2025]):
        s = shots[(shots["season"] == season) & (shots["y_m"] < 12.4)]
        hb = ax.hexbin(s["x_m"], s["y_m"], gridsize=24, extent=extent, cmap="Blues", norm=norm, mincnt=1,
                       linewidths=0)
        draw_half_court(ax, color="#444444")
        share = by_season.loc[season, "share"]
        ax.set_title(f"{season_label(season)}: {share:.1%} of shots are threes", loc="center")
    cbar = fig.colorbar(hb, ax=axes, shrink=0.7, pad=0.02)
    cbar.set_ticks([1, 10, 100, 1000], labels=["1", "10", "100", "1000"])
    cbar.set_label("Shots per area (log scale)")
    cbar.outline.set_visible(False)
    save(fig, "h4_shot_maps.png")


if __name__ == "__main__":
    main()
