"""Append the model's pre-kickoff forecasts for upcoming games to data/ledger/forecasts.csv.

This is the prospective research ledger (PRD FR08): records are written before kickoff and never
edited, so later evaluation cannot use hindsight. Outcomes are joined at evaluation time from nflverse.
"""

import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from data import fixture_status, load_depth_chart, load_injuries, load_player_stats, read_schedule, reconcile_appearances
from model import CONFIG, HISTORY_START, add_game_context
from starters import incumbent_outcomes, normalise_teams, start_rates
from weekly import weekly_table

LEDGER = Path(__file__).resolve().parent / "data" / "ledger" / "forecasts.csv"
FIELDS = ["frozen_at_utc", "model_version", "code_commit", "season", "week", "game_id", "Kickoff", "Team", "Opponent",
          "player_id", "QB", "Injury report", "Chance of starting", "Starter evidence", "Expected margin", "Game total",
          "Expected attempts", "P(1+ INT)", "Fair odds (decimal)"]


def model_version():
    return "attempts-" + hashlib.sha256(json.dumps(CONFIG, sort_keys=True).encode()).hexdigest()[:8]


def main(days_ahead=7):
    now = datetime.now(timezone.utc)
    season = now.year if now.month >= 3 else now.year - 1
    schedule = read_schedule()
    frames = []
    for year in range(HISTORY_START, season + 1):
        try:
            frames.append(load_player_stats(year)[0])
        except Exception as error:
            if year < season:
                raise
            print(f"{year} player stats unavailable: {error}")
    appearances = reconcile_appearances(pd.concat(frames, ignore_index=True), schedule)
    starts = add_game_context(appearances.loc[appearances["Starter status"].eq("Starter")], schedule)
    injuries = normalise_teams(pd.concat([load_injuries(y) for y in range(HISTORY_START, season + 1)], ignore_index=True))
    outcomes = incumbent_outcomes(starts, injuries)
    rates = start_rates(outcomes.loc[outcomes.season.lt(season)]).set_index("Injury category")["Chance of starting"].to_dict()
    try:
        depth = load_depth_chart(season)
    except Exception:
        depth = None
    games = schedule.assign(Status=fixture_status(schedule, now))
    kickoff = pd.to_datetime(games.gameday + " " + games.gametime, errors="coerce").dt.tz_localize(
        "America/New_York", ambiguous="NaT", nonexistent="NaT")
    upcoming = games.loc[games.Status.eq("Upcoming") & games.game_type.isin(["REG", "POST"])
                         & (kickoff - pd.Timestamp(now)).dt.total_seconds().le(days_ahead * 86400)]
    if upcoming.empty:
        print("No games in the next week.")
        return 0
    table = weekly_table(upcoming, starts, injuries, depth, rates)
    table = table.assign(
        frozen_at_utc=now.strftime("%Y-%m-%dT%H:%M:%SZ"), model_version=model_version(),
        code_commit=os.environ.get("GITHUB_SHA") or subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
        season=[s for s in upcoming.season for _ in (0, 1)], week=[w for w in upcoming.week for _ in (0, 1)],
    )
    table = table.reindex(columns=FIELDS)
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(LEDGER, mode="a", header=not LEDGER.exists(), index=False)
    print(f"Froze {len(table)} forecasts ({model_version()}) for {upcoming.game_id.nunique()} games.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
