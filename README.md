# What wins EuroLeague games?

Final project for the Data Science course. It uses six seasons of EuroLeague basketball
data (2021-22 to 2026-27) to test six hypotheses about home advantage, the "four factors"
of winning, pre-game prediction, the growth of three-point shooting, a regression model of
team strength and the probability of winning during a game.

## Research question and hypotheses

**What determines who wins a EuroLeague game?**

| # | Hypothesis | Method | Result |
|---|---|---|---|
| H1 | The home team wins more than 50% of games | One-sided exact binomial test; team-strength-adjusted regression | **Confirmed**: 63.2% (95% CI 60.8-65.4%), p ≈ 8×10⁻²⁸. Between two equal teams: +3.8 points, 65.8% home wins |
| H2 | Shooting efficiency matters more for winning than turnovers, offensive rebounds and free throws | OLS and logistic regression on standardised four-factor differentials, bootstrap, dominance analysis | **Confirmed**: 11.2 points per SD, against 6.0, 4.4 and 1.7; shooting explains 0.69 of R² = 0.94. Per percentage point, shooting and turnovers are worth about the same |
| H3 | Outcomes can be predicted better than "the home team always wins" | Elo ratings, logistic regression, gradient boosting; chronological train/test split | **Partly**: accuracy 64.4% (Elo) against 61.7%, not significant (McNemar, one-sided p = 0.078); all three models give significantly better probabilities (log loss, p = 0.003-0.03) |
| H4 | The three-point share of shot attempts grows every season | Linear trend on the six season shares, exact permutation test | **Not confirmed as stated**: 39.9% → 41.3% overall (+0.23 pp per season, p = 0.04), but 2 of 5 seasons fell and without 2021-22 there is no trend (p = 0.23). The clearer change: mid-range shots fell, shots at the rim rose |
| H5 | A regression model of team strength beats the home-team rule, and ridge/lasso regularisation improves it | Linear regression with club dummy variables, ridge, lasso; walk-forward forecasts | **Partly**: clearly better probabilities than the baseline (log loss 0.627 against 0.667, p = 0.001), lowest log loss of all models but not significantly better than Elo (0.637, p = 0.08); regularisation gain small and not significant |
| H6 | (a) The half-time leader wins more than 75% of games; (b) a lead is worth more the less time remains | Binomial test; logistic regression with a lead × time-left interaction, game-clustered SEs; Stern's random-walk form | **(a) Not confirmed**: 73.6% (95% CI 71.5-75.7%), no evidence above 75%. **(b) Confirmed**: interaction z = −13; time-aware model beats lead-only on unseen seasons |

H1-H4 were formulated before the analysis. H5 and H6 were added in a second iteration.

**Additional findings** (computed in the same scripts):

- *Where home advantage comes from* (`h2`). In games at a real home venue the home team wins by
  3.9 points on average. Its better shooting is worth about 1.8 points and its fewer turnovers
  about 1.5; rebounding (0.2) and free throws (0.1) add almost nothing, and 0.3 points are left
  unexplained. A referee-bias story would show up in free throws, so this points elsewhere.
- *Is home advantage shrinking?* (`h1`). The mean home margin by season falls by about 0.2 points
  a season (4.5 in 2022-23, 3.0 so far in 2026-27; p = 0.04 on six season means).
- *Shot locations* (`h4`). Mid-range twos fell from 11.2% to about 8.5% of shots (permutation
  p = 0.02) and shots at the rim rose from 31.6% to about 34.5% (p = 0.05). Points per shot
  explain why: 1.32 at the rim, 1.08 from three, about 0.8 for other twos.

## Data

**Source.** The public EuroLeague live-statistics API (`live.euroleague.net`), accessed through
the open-source Python package [`euroleague-api`](https://pypi.org/project/euroleague-api/)
(version 0.1.1). The package is an unofficial wrapper; the data itself belongs to Euroleague
Basketball and is used here for educational purposes only.

**Coverage.** Every game played from 30 September 2021 to 12 November 2026: five complete
seasons and the first 11 rounds of 2026-27. A season is identified by its starting year
(`2025` = the 2025-26 season).

| Table | Rows | One row is | Main columns |
|---|---|---|---|
| `games` | 1,797 | a game | round, date, home and away team, final score |
| `game_metadata` | 1,797 | a game | arena, capacity, coaches, referees, quarter scores |
| `boxscore_players` | 49,891 | a player in a game | minutes, points, shots made/attempted, rebounds, assists, turnovers, fouls, plus/minus |
| `boxscore_quarters` | 3,594 | a team in a game | points per quarter and overtime |
| `shots` | 275,766 | a shot | player, made or missed, court coordinates, zone, fast break, second chance |
| `play_by_play` | 957,057 | a game event | time, player, event type, running score |

**The raw data is not stored in this repository** (about 130 MB as downloaded). Run the download script
below to reproduce it.

**Data quality notes.**

- Team totals match the official final score in all 1,797 games; no games are missing.
- Shot coordinates are in centimetres with the basket at (0, 0).
- The shots table lists made free throws but not missed ones, so free throws are taken from
  the box score instead.
- 108 games were played at a neutral venue and are excluded from the home-advantage test:
  19 Final Four games; 75 "home" games of Maccabi and Hapoel Tel Aviv played abroad since
  October 2023 (Belgrade, Sofia, Botevgrad, Limassol); and 14 games that other clubs moved
  abroad (Turkish clubs hosting the Israeli clubs in Riga, Podgorica, Kaunas, Munich and other
  cities, and Dubai's games in Sarajevo and Zenica). They were found by listing every arena each
  club used as the home team.
- In the play-by-play, a few hundred plays have a wrong clock stamp. The script follows the play
  order instead; the resulting quarter-end scores match the official ones in all but one game.
- The 2026-27 season is incomplete, so its figures carry wider uncertainty.

## Project plan

The project follows the CRISP-DM process.

| Stage | What was done | Where |
|---|---|---|
| 1. Business understanding | Research question and hypotheses with expected results and risks | this file |
| 2. Data understanding | Source selection, download, structure and quality checks | `src/download_data.py` |
| 3. Data preparation | Team-level table, four factors, possessions and ratings, neutral-venue flag, shot distances | `src/prepare_data.py` |
| 4. Modelling | Statistical tests and models for H1-H6 | `src/h1_…` to `src/h6_…` |
| 5. Evaluation | Confidence intervals, bootstrap, held-out test seasons, robustness checks | `results/` |
| 6. Communication | Figures, final report and presentation | `figures/` |

**Risks identified in advance, and how they were handled.**

- *Data leakage.* H2 uses statistics from the game it explains, so it describes why teams win
  but cannot forecast. H3 uses only information available before tip-off (every rolling
  feature is shifted by one game) and is evaluated on seasons the model never saw.
- *Small sample for prediction.* With about 1,800 games, only simple models were used. Model
  settings were chosen by training on 2021-2023 and checking on 2024, never on the test seasons.
- *Too few seasons for a trend.* Six seasons give only six data points for H4, so the trend is
  tested on season totals, not on thousands of team-games.
- *API rate limits.* The download script pauses between requests and retries with backoff.

## Methods in brief

**Four factors (Oliver, 2004)**, computed per team per game:

- Effective field-goal percentage: `eFG% = (FGM + 0.5 × 3PM) / FGA`
- Turnover rate: `TOV% = TOV / (FGA + 0.44 × FTA + TOV)`
- Offensive rebound rate: `ORB% = ORB / (ORB + opponent DRB)`
- Free-throw rate: `FTr = FTA / FGA`

**H1.** With `X` home wins in `n` games, test `H0: p = 0.5` against `H1: p > 0.5` using the
exact binomial distribution; intervals are Wilson score intervals.

**H2.** Each factor is expressed as home minus away and standardised to mean 0, SD 1. Then
`margin = β0 + Σ βk·zk + ε` (OLS) and `P(home win) = 1 / (1 + e^-(β0 + Σ βk·zk))` (logistic).
Because the predictors share a scale, `|βk|` can be compared directly; 2,000 bootstrap
resamples check that the ordering is stable. "Per SD" favours factors that vary a lot between
teams, so I also report effects per percentage point and a dominance analysis (each factor's
average contribution to R² over all subsets of the other factors).

**H3.** Elo ratings: expected score `E = 1 / (1 + 10^(-(R_home − R_away + H) / 400))`, update
`R ← R + K·(result − E)`, with 75% of a rating carried over between seasons. `K` and `H` are
chosen on the training seasons only. Models are trained on 2021-2024 and tested on 2025-2026,
and compared by accuracy, log loss, Brier score and AUC; McNemar's exact test (one-sided) and
a bootstrap / paired t-test of the per-game log loss compare each model with the baseline.

**H4.** `share_s = β0 + β1·season_s + ε` on the six season shares (one-sided t-test, 4 degrees
of freedom), plus an exact permutation test over all 720 orderings of the seasons. A first
version used team-games as observations, which treats 3,600 rows as independent and gave a
far too small p-value (0.001); it is kept only for comparison. Robustness checks: full seasons
only, first 11 rounds of each season, and excluding the first season. The same test is applied
to the share of shots at the rim (< 2 m), short twos (2-4 m) and mid-range twos (4 m to the line).

**H5.** One row per team per game: `points = μ + offence[team] + defence[opponent] + h·home + ε`,
a regression on dummy variables with weights `exp(−age/τ)` (scaled to mean 1). OLS minimises `Σ w(y − xβ)²`; ridge
adds `α·Σβ²` and the lasso `α·Σ|β|`. Forecasts are walk-forward (refit before each match day on
earlier games only); `τ` and `α` are chosen on seasons 2022-2024 and tested on the same 506
games as H3.

**H6.** The home lead is read from the play-by-play table at the end of each minute. H6b is
tested with `P(home wins) = sigmoid(β0 + β1·lead + β2·lead·r)`, where `r` is the share of the
game remaining; `β2 < 0` means a lead counts for more as time runs out. Standard errors are
clustered by game. The best-fitting form follows Stern (1994):
`P(home wins) = sigmoid(c1·lead/√r + c2·√r)`. Games are split by season, and the model
comparison resamples whole games.

## How to run

Requires Python 3.10 or newer.

```bash
python3 -m venv .venv
```

```bash
.venv/bin/pip install -r requirements.txt
```

Download the data. The API is slow and rate-limited: allow about 70 minutes per full season.

```bash
.venv/bin/python src/download_data.py 2021 2022 2023 2024 2025 2026
```

Merge the per-season files into one file per table in `data/combined/`:

```bash
.venv/bin/python src/combine_data.py
```

Build the analysis tables in `data/processed/`:

```bash
.venv/bin/python src/prepare_data.py
```

Run the six analyses. Each prints its results, writes a JSON file to `results/` and saves
its charts to `figures/`.

```bash
.venv/bin/python src/h1_home_advantage.py
```

```bash
.venv/bin/python src/h2_four_factors.py
```

```bash
.venv/bin/python src/h3_prediction.py
```

```bash
.venv/bin/python src/h4_three_point_trend.py
```

```bash
.venv/bin/python src/h5_team_ratings.py
```

```bash
.venv/bin/python src/h6_win_probability.py
```

## Repository structure

```
├── README.md
├── requirements.txt
├── src/
│   ├── download_data.py         # downloads seasons from the EuroLeague API
│   ├── combine_data.py          # merges seasons into one CSV per table
│   ├── prepare_data.py          # cleaning and feature engineering
│   ├── plotstyle.py             # shared chart style and helpers
│   ├── h1_home_advantage.py
│   ├── h2_four_factors.py
│   ├── h3_prediction.py
│   ├── h4_three_point_trend.py
│   ├── h5_team_ratings.py       # imports the data set built in h3_prediction.py
│   └── h6_win_probability.py
├── data/                        # not in the repository
│   ├── raw/<season>/            # one folder per season, as downloaded
│   ├── combined/                # all seasons merged, one CSV per table
│   └── processed/               # team_games.csv, games.csv, shots.csv
├── results/                     # one JSON file of numbers per hypothesis
└── figures/                     # charts used in the report
```

## Limitations

- Games are treated as independent observations, although the same teams appear repeatedly.
- The home-advantage figure describes the league as a whole; team-level differences rest on
  40-100 games each and are less certain.
- H2 measures association within a game, not cause.
- The prediction test covers 506 games, so differences of two or three percentage points
  cannot be distinguished from chance.
- Rosters change every summer, which limits how much past seasons say about the next one.

## References

- Oliver, D. (2004). *Basketball on Paper: Rules and Tools for Performance Analysis*. Potomac Books.
- Elo, A. E. (1978). *The Rating of Chessplayers, Past and Present*. Arco.
- Hoerl, A. E., & Kennard, R. W. (1970). Ridge regression: biased estimation for nonorthogonal problems. *Technometrics*, 12(1), 55-67.
- Tibshirani, R. (1996). Regression shrinkage and selection via the lasso. *JRSS B*, 58(1), 267-288.
- Stern, H. S. (1994). A Brownian motion model for the progress of sports scores. *JASA*, 89(427), 1128-1134.
- `euroleague-api` Python package: https://pypi.org/project/euroleague-api/
