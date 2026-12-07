"""Append current QB interception prop prices to data/odds/interception_odds.csv.

Needs the environment variable ODDS_API_KEY (free key from https://the-odds-api.com).
Each game with props costs one credit of the free plan's 500 per month. Every run that reaches the
API appends the time and the credits left to data/odds/api_credits.csv (never the API key).

    python capture_odds.py            # every game in the next four days
    python capture_odds.py --closing  # closing prices: only games starting within the next hour,
                                      # each fetched once (used for closing line value)
"""

import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from data import load_depth_chart, load_player_stats, read_schedule
from odds import CLOSING_WINDOW, CREDITS_FILE, ODDS_FILE, capture, closing_captured, load_odds, repair_game_ids


def roster(season):
    pieces = []
    try:
        depth = load_depth_chart(season)
        pieces.append(depth.rename(columns={"gsis_id": "player_id"})[["player_id", "player_name", "team"]])
    except Exception as error:
        print(f"Depth chart unavailable: {error}")
    try:
        stats = load_player_stats(season)[0]
        pieces.append(stats[["player_id", "player_display_name", "team"]].rename(columns={"player_display_name": "player_name"}))
    except Exception as error:
        print(f"Player stats unavailable: {error}")
    return pd.concat(pieces).drop_duplicates() if pieces else pd.DataFrame(columns=["player_id", "player_name", "team"])


def record_credits(remaining, now, path=None):
    """Append one line with the run time (UTC) and the credits left. Only these two values are saved."""
    path = Path(path or CREDITS_FILE)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = pd.DataFrame({"checked_at_utc": [now.strftime("%Y-%m-%dT%H:%M:%SZ")],
                         "credits_remaining": [pd.to_numeric(remaining, errors="coerce")]})
    line.to_csv(path, mode="a", header=not path.exists() or path.stat().st_size == 0, index=False)


def main():
    key = os.environ.get("ODDS_API_KEY")
    if not key:
        print("ODDS_API_KEY is not set; nothing captured.")
        return 0
    now = datetime.now(timezone.utc)
    season = now.year if now.month >= 3 else now.year - 1
    schedule = read_schedule()
    closing = "--closing" in sys.argv[1:]
    if closing:
        rows, remaining = capture(key, schedule, roster(season), now=now, within=CLOSING_WINDOW,
                                  skip_events=closing_captured(load_odds()))
    else:
        rows, remaining = capture(key, schedule, roster(season), now=now)
    record_credits(remaining, now)
    print(f"Captured {len(rows)} {'closing ' if closing else ''}quotes; {remaining} API credits left this month.")
    if rows.empty:
        return 0
    unmatched = rows.loc[rows.player_id.isna() | rows.game_id.isna(), "player_name"].unique()
    if len(unmatched):
        print("Could not match: " + ", ".join(map(str, unmatched)))
    ODDS_FILE.parent.mkdir(parents=True, exist_ok=True)
    combined = pd.concat([repair_game_ids(load_odds(), schedule), rows], ignore_index=True).drop_duplicates(
        ["event_id", "sportsbook", "player_name", "point", "quoted_at_utc"], keep="last")
    combined.to_csv(ODDS_FILE, index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
