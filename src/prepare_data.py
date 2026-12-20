from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"

ISRAELI_CLUBS = ["TEL", "HTA"]  # home games abroad since Oct 2023
ARENAS_IN_ISRAEL = ["MENORA MIVTACHIM ARENA", "PAIS ARENA JERUSALEM"]

MOVED_GAMES = {  # other games moved abroad (from listing each club's home arenas)
    "IST": ["MORACA", "ARENA RIGA", "XIAOMI ARENA"],
    "ULK": ["SAP GARDEN", "KALNAPILIO ARENA", "ZALGIRIO ARENA"],
    "DUB": ["ZETRA ARENA", "ARENA HUSEJIN SMAJLOVIC ZENICA"],
}

BOX_COLUMNS = {  # API name -> short name
    "Points": "pts",
    "FieldGoalsMade2": "fg2m",
    "FieldGoalsAttempted2": "fg2a",
    "FieldGoalsMade3": "fg3m",
    "FieldGoalsAttempted3": "fg3a",
    "FreeThrowsMade": "ftm",
    "FreeThrowsAttempted": "fta",
    "OffensiveRebounds": "orb",
    "DefensiveRebounds": "drb",
    "Assistances": "ast",
    "Steals": "stl",
    "Turnovers": "tov",
    "FoulsCommited": "pf",
}
STATS = list(BOX_COLUMNS.values())


def is_neutral(meta):
    final_four = meta["Phase"].str.upper() == "FINAL FOUR"
    israeli_abroad = meta["CodeTeamA"].isin(ISRAELI_CLUBS) & ~meta["Stadium"].isin(ARENAS_IN_ISRAEL)
    moved = pd.Series(False, index=meta.index)
    for club, stadiums in MOVED_GAMES.items():
        moved = moved | ((meta["CodeTeamA"] == club) & meta["Stadium"].isin(stadiums))
    return final_four | israeli_abroad | moved


def add_four_factors(df, me, them):
    fga = df[me + "fg2a"] + df[me + "fg3a"]  # me / them = "" or "opp_"
    fgm = df[me + "fg2m"] + df[me + "fg3m"]
    df[me + "fga"] = fga
    df[me + "efg"] = (fgm + 0.5 * df[me + "fg3m"]) / fga
    df[me + "tov_pct"] = df[me + "tov"] / (fga + 0.44 * df[me + "fta"] + df[me + "tov"])
    df[me + "orb_pct"] = df[me + "orb"] / (df[me + "orb"] + df[them + "drb"])
    df[me + "ft_rate"] = df[me + "fta"] / fga  # FTA/FGA version of the free throw factor
    df[me + "fg3_share"] = df[me + "fg3a"] / fga
    df[me + "poss"] = fga + 0.44 * df[me + "fta"] - df[me + "orb"] + df[me + "tov"]


def build_team_games():
    box = pd.read_csv(DATA / "combined" / "boxscore_players.csv", low_memory=False)
    meta = pd.read_csv(DATA / "combined" / "game_metadata.csv")

    team = box[box["Player"] == "Total"]  # API has a "Total" row per team
    team = team[["Season", "Gamecode", "Team", "Home"] + list(BOX_COLUMNS)]
    team = team.rename(columns=BOX_COLUMNS)
    team = team.rename(columns={"Season": "season", "Gamecode": "gamecode", "Team": "team", "Home": "home"})

    meta["neutral"] = is_neutral(meta)
    meta["date"] = pd.to_datetime(meta["Date"], format="%d/%m/%Y")
    meta["phase"] = meta["Phase"].str.title()
    meta = meta.rename(columns={"Season": "season", "Gamecode": "gamecode",
                                "Round": "round", "Stadium": "stadium"})
    meta = meta[["season", "gamecode", "date", "round", "phase", "stadium", "neutral"]]
    team = team.merge(meta, on=["season", "gamecode"])

    opp = team[["season", "gamecode", "team"] + STATS].copy()  # opponent's numbers on the same row
    opp.columns = ["season", "gamecode", "opp"] + ["opp_" + c for c in STATS]
    team = team.merge(opp, on=["season", "gamecode"])
    team = team[team["team"] != team["opp"]].reset_index(drop=True)

    add_four_factors(team, "", "opp_")
    add_four_factors(team, "opp_", "")

    team["margin"] = team["pts"] - team["opp_pts"]
    team["win"] = (team["margin"] > 0).astype(int)
    possessions = (team["poss"] + team["opp_poss"]) / 2
    team["off_rating"] = 100 * team["pts"] / possessions
    team["def_rating"] = 100 * team["opp_pts"] / possessions
    team["net_rating"] = team["off_rating"] - team["def_rating"]

    n_games = len(team[["season", "gamecode"]].drop_duplicates())
    assert len(team) == 2 * n_games  # two rows per game
    assert (team["margin"] != 0).all()

    team = team.sort_values(["date", "gamecode", "home"], ascending=[True, True, False])
    return team.reset_index(drop=True)


def build_games(team):
    home = team[team["home"] == 1].copy()
    games = home[["season", "gamecode", "date", "round", "phase", "stadium", "neutral",
                  "team", "opp", "pts", "opp_pts", "margin", "win"]]
    games = games.rename(columns={"team": "home_team", "opp": "away_team", "pts": "home_pts",
                                  "opp_pts": "away_pts", "win": "home_win"})
    for f in ["efg", "tov_pct", "orb_pct", "ft_rate"]:
        games["d_" + f] = home[f] - home["opp_" + f]
    return games.reset_index(drop=True)


def build_shots():
    shots = pd.read_csv(DATA / "combined" / "shots.csv", low_memory=False)
    shots = shots[shots["ID_ACTION"].isin(["2FGA", "2FGM", "3FGA", "3FGM"])].copy()  # field goals only
    shots["is_three"] = shots["ID_ACTION"].str.startswith("3").astype(int)
    shots["made"] = shots["ID_ACTION"].str.endswith("M").astype(int)
    shots["x_m"] = shots["COORD_X"] / 100  # cm -> m, basket at (0, 0)
    shots["y_m"] = shots["COORD_Y"] / 100
    shots["dist_m"] = np.sqrt(shots["x_m"] ** 2 + shots["y_m"] ** 2)
    shots = shots.rename(columns={"Season": "season", "Gamecode": "gamecode", "TEAM": "team",
                                  "PLAYER": "player", "ZONE": "zone"})
    return shots[["season", "gamecode", "team", "player", "is_three", "made", "x_m", "y_m", "dist_m", "zone"]]


if __name__ == "__main__":
    out = DATA / "processed"
    out.mkdir(parents=True, exist_ok=True)

    team_games = build_team_games()
    games = build_games(team_games)
    shots = build_shots()

    team_games.to_csv(out / "team_games.csv", index=False)
    games.to_csv(out / "games.csv", index=False)
    shots.to_csv(out / "shots.csv", index=False)

    print("team_games:", team_games.shape, " games:", games.shape, " shots:", shots.shape)
    print("neutral venue games:", games["neutral"].sum())
    print(team_games[["efg", "tov_pct", "orb_pct", "ft_rate", "poss", "off_rating"]].describe().round(3))
