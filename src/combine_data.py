from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW, COMBINED = ROOT / "data" / "raw", ROOT / "data" / "combined"
TABLES = ["games", "game_metadata", "boxscore_players", "boxscore_quarters", "shots", "play_by_play"]

if __name__ == "__main__":
    COMBINED.mkdir(parents=True, exist_ok=True)
    seasons = sorted(int(p.name) for p in RAW.iterdir() if p.name.isdigit())
    for table in TABLES:
        frames = []
        for season in seasons:
            df = pd.read_csv(RAW / str(season) / f"{table}.csv", low_memory=False)
            if "Season" not in df.columns:
                df.insert(0, "Season", season)
            frames.append(df)
        combined = pd.concat(frames, ignore_index=True)
        combined.to_csv(COMBINED / f"{table}.csv", index=False)
        print(f"{table}: {len(combined)} rows from seasons {seasons[0]}-{seasons[-1]}")
