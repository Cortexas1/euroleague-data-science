# usage: python src/download_data.py 2024 2025   (no arguments = current season)

import logging
import sys
import time
from pathlib import Path

import pandas as pd
from euroleague_api.boxscore_data import BoxScoreData
from euroleague_api.game_metadata import GameMetadata
from euroleague_api.play_by_play_data import PlayByPlay
from euroleague_api.shot_data import ShotData

COMPETITION = "E"  # E = EuroLeague, U = EuroCup
CURRENT_SEASON = 2026
RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
PAUSE_SECONDS = 1.0
MAX_RETRIES = 6

logging.getLogger("euroleague_api").setLevel(logging.CRITICAL)


def with_retry(fetch, label: str):  # waits 10s, 20s, 40s... between tries
    for attempt in range(MAX_RETRIES):
        try:
            result = fetch()
            time.sleep(PAUSE_SECONDS)
            return result
        except Exception as exc:
            wait = 10 * 2**attempt
            print(f"  {label}: {type(exc).__name__}, retrying in {wait}s", flush=True)
            time.sleep(wait)
    print(f"  {label}: GIVING UP after {MAX_RETRIES} attempts", flush=True)
    return None


def download_season(season: int) -> None:
    out_dir = RAW_DIR / str(season)
    out_dir.mkdir(parents=True, exist_ok=True)

    boxscore = BoxScoreData(COMPETITION)
    games = with_retry(lambda: boxscore.get_gamecodes_season(season), "games")
    if games is None:
        return
    games.to_csv(out_dir / "games.csv", index=False)
    played = games.loc[games["played"], "gameCode"].astype(int).tolist()
    print(f"[{season}] {len(games)} games listed, {len(played)} played", flush=True)

    per_game = {
        "game_metadata": GameMetadata(COMPETITION).get_game_metadata,
        "boxscore_players": boxscore.get_players_boxscore_stats,
        "boxscore_quarters": boxscore.get_teams_boxscore_quarter_scores,
        "shots": ShotData(COMPETITION).get_game_shot_data,
        "play_by_play": PlayByPlay(COMPETITION).get_game_play_by_play_data,
    }

    for name, fetch_game in per_game.items():
        frames, missing = [], []
        for code in played:
            df = with_retry(lambda: fetch_game(season, code), f"{name} game {code}")
            if df is None or df.empty:
                missing.append(code)
            else:
                frames.append(df)
        if frames:
            table = pd.concat(frames, ignore_index=True)
            table.to_csv(out_dir / f"{name}.csv", index=False)
            print(
                f"[{season}] saved {name}.csv: {table.shape[0]} rows x {table.shape[1]} cols, "
                f"{len(frames)}/{len(played)} games, missing: {missing or 'none'}",
                flush=True,
            )
        else:
            print(f"[{season}] FAILED {name}: no data", flush=True)


if __name__ == "__main__":
    seasons = [int(s) for s in sys.argv[1:]] or [CURRENT_SEASON]
    for s in seasons:
        download_season(s)
