"""Read and reconcile the nflverse player and schedule feeds."""

from datetime import datetime, timezone

import pandas as pd

BASE = "https://github.com/nflverse/nflverse-data/releases/download/"
TEAM_WEEK = ["season", "week", "team"]
PLAYER_ALIASES = {
    "player_display_name": ("player_name", "display_name"),
    "interceptions": ("passing_interceptions",),
    "attempts": ("passing_attempts", "pass_attempts"),
    "season_type": ("game_type",),
    "opponent_team": ("opponent",),
    "position": ("position_group",),
    "team": ("recent_team",),
}


def require_columns(frame, required):
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")


def prepare_player_stats(frame, season):
    frame = frame.copy()
    for column, aliases in PLAYER_ALIASES.items():
        if column not in frame:
            alias = next((name for name in aliases if name in frame), None)
            if alias is not None:
                frame = frame.rename(columns={alias: column})
    require_columns(frame, [
        "week", "position", "attempts", "season_type", "interceptions",
        "player_display_name", "team", "player_id",
    ])
    if "season" in frame and not frame.season.eq(season).all():
        raise ValueError("Player feed contains rows outside the requested season")
    frame["season"] = season
    qbs = frame.loc[frame.position.eq("QB") & frame.season_type.eq("REG")].copy()
    qbs["attempts"] = pd.to_numeric(qbs.attempts, errors="raise")
    if not qbs.attempts.ge(0).all() or not qbs.attempts.mod(1).eq(0).all():
        raise ValueError("QB attempts must be non-negative integers")
    qbs = qbs.loc[qbs.attempts.gt(0)].copy()
    qbs["interceptions"] = pd.to_numeric(qbs.interceptions, errors="raise")
    valid_ints = qbs.interceptions.between(0, qbs.attempts) & qbs.interceptions.mod(1).eq(0)
    if not valid_ints.all():
        raise ValueError("QB interceptions must be integers between zero and pass attempts")
    if qbs[TEAM_WEEK + ["player_id", "player_display_name"]].isna().any().any():
        raise ValueError("QB feed is missing required appearance identifiers")
    qbs = qbs.drop_duplicates()
    if qbs.duplicated(TEAM_WEEK + ["player_id"]).any():
        raise ValueError("Conflicting QB records share the same appearance key")
    return qbs


def load_player_stats(season):
    errors = []
    for path in [f"stats_player/stats_player_week_{season}.parquet",
                 f"player_stats/player_stats_{season}.parquet"]:
        try:
            return prepare_player_stats(pd.read_parquet(BASE + path), season), datetime.now(timezone.utc)
        except Exception as error:
            errors.append(f"{path}: {error}")
    raise RuntimeError("; ".join(errors))


def read_schedule():
    schedule = pd.read_csv(BASE + "schedules/games.csv")
    require_columns(schedule, [
        "season", "week", "game_type", "home_team", "away_team",
        "home_score", "away_score", "home_qb_id", "away_qb_id",
    ])
    return schedule


def schedule_team_games(schedule):
    regular = schedule.loc[schedule.game_type.eq("REG")].reset_index(drop=True)
    sides = []
    for side in ("home", "away"):
        rows = regular[["season", "week"]].copy()
        rows["team"] = regular[f"{side}_team"]
        rows["starter_id"] = regular[f"{side}_qb_id"].astype("string")
        rows["Schedule QB"] = regular.get(f"{side}_qb_name")
        rows["Venue"] = side.title()
        rows["completed"] = regular[["home_score", "away_score"]].notna().all(axis=1)
        sides.append(rows)
    games = pd.concat(sides, ignore_index=True)
    games["ambiguous"] = games.duplicated(TEAM_WEEK, keep=False)
    return games


def reconcile_appearances(players, schedule):
    """Match IDs and infer sole candidates on completed, unambiguous team-weeks."""
    players = players.copy()
    players["one_plus"] = players.interceptions.gt(0).astype(int)
    if schedule is None:
        return players.assign(Venue="Unknown", **{
            "Starter status": "Unknown", "Reconciled status": "Unknown",
        })
    games = schedule_team_games(schedule)
    lookup = games.loc[~games.ambiguous, TEAM_WEEK + ["starter_id", "Venue", "completed"]]
    players = players.merge(lookup, on=TEAM_WEEK, how="left", validate="many_to_one")
    players["Venue"] = players.Venue.fillna("Unknown")
    known = players["completed"].eq(True) & players.starter_id.notna()
    matched = known & players.player_id.astype("string").eq(players.starter_id).fillna(False)
    players["Starter status"] = "Unknown"
    players.loc[known, "Starter status"] = "Non-starter"
    players.loc[matched, "Starter status"] = "Starter"
    players["Reconciled status"] = players["Starter status"]
    groups = players.assign(matched=matched).groupby(TEAM_WEEK)
    mismatch = known & ~groups.matched.transform("any")
    sole = groups.matched.transform("size").eq(1)
    players.loc[mismatch & sole, "Reconciled status"] = "Inferred starter"
    players.loc[mismatch & ~sole, "Reconciled status"] = "Unresolved"
    return players


def starter_coverage(appearances, schedule, seasons):
    """Count coverage per completed schedule team-game, including absent QB rows."""
    games = schedule_team_games(schedule)
    games = games.loc[games.completed & games.season.isin(seasons)].copy()
    appearances = appearances.assign(
        matched=appearances["Starter status"].eq("Starter"),
        names=appearances.player_display_name.astype(str),
        ids=appearances.player_id.astype(str),
    )
    candidates = appearances.groupby(TEAM_WEEK).agg(
        candidates=("ids", "size"),
        matches=("matched", "sum"),
        names=("names", "; ".join),
        ids=("ids", "; ".join),
    )
    games = games.join(candidates, on=TEAM_WEEK)
    games[["matches", "candidates"]] = games[["matches", "candidates"]].fillna(0).astype(int)
    games["covered"] = games.matches.eq(1) & ~games.ambiguous
    coverage = games.groupby("season").agg(
        **{"Completed team games": ("covered", "size"),
           "Schedule-matched team games": ("covered", "sum")}
    )
    coverage["Discrepancies"] = coverage["Completed team games"] - coverage["Schedule-matched team games"]
    issues = games.loc[~games.covered].copy()
    issues["Diagnostic"] = "No matching qualifying QB ID"
    issues.loc[issues.candidates.eq(0), "Diagnostic"] = "No qualifying QB rows"
    issues.loc[issues.starter_id.isna(), "Diagnostic"] = "Missing schedule ID"
    issues.loc[issues.ambiguous, "Diagnostic"] = "Ambiguous schedule team-week"
    issues = issues.rename(columns={
        "season": "Season", "week": "Week", "team": "Team", "starter_id": "Schedule QB ID",
        "names": "Observed QBs", "ids": "Observed IDs", "matches": "Matching records",
        "candidates": "Qualifying QBs",
    })
    return coverage.reset_index(), issues[[
        "Season", "Week", "Team", "Schedule QB", "Schedule QB ID", "Observed QBs",
        "Observed IDs", "Matching records", "Qualifying QBs", "Diagnostic",
    ]]


def fixture_status(schedule, now):
    """Classify from final scores and the scheduled Eastern kickoff."""
    status = pd.Series("Kickoff time unavailable", index=schedule.index)
    if {"gameday", "gametime"}.issubset(schedule.columns):
        kickoff = pd.to_datetime(
            schedule.gameday.astype("string") + " " + schedule.gametime.astype("string"),
            format="%Y-%m-%d %H:%M", errors="coerce",
        ).dt.tz_localize("America/New_York", ambiguous="NaT", nonexistent="NaT")
        status.loc[kickoff.gt(now)] = "Upcoming"
        status.loc[kickoff.le(now)] = "Final score pending"
    status.loc[schedule[["home_score", "away_score"]].notna().all(axis=1)] = "Completed"
    return status


def load_injuries(season):
    """Weekly official injury reports for quarterbacks (nflverse, from the NFL)."""
    frame = pd.read_parquet(BASE + f"injuries/injuries_{season}.parquet")
    require_columns(frame, ["season", "week", "team", "gsis_id", "position", "report_status"])
    frame = frame.loc[frame.position.eq("QB")]
    fields = ["season", "week", "team", "gsis_id", "full_name", "report_status", "practice_status"]
    return frame[[f for f in fields if f in frame]].drop_duplicates(["season", "week", "team", "gsis_id"], keep="last")


def load_depth_chart(season):
    """Latest quarterback depth chart per team. Only the dated (2025+) feed format is supported."""
    frame = pd.read_parquet(BASE + f"depth_charts/depth_charts_{season}.parquet")
    if not {"dt", "team", "gsis_id", "pos_abb", "pos_rank"}.issubset(frame):
        return pd.DataFrame(columns=["team", "gsis_id", "player_name", "pos_rank", "dt"])
    qbs = frame.loc[frame.pos_abb.eq("QB")].copy()
    qbs["dt"] = pd.to_datetime(qbs.dt, utc=True)
    latest = qbs.groupby("team").dt.transform("max")
    qbs = qbs.loc[qbs.dt.eq(latest)].sort_values(["team", "pos_rank"])
    return qbs[["team", "gsis_id", "player_name", "pos_rank", "dt"]].drop_duplicates(["team", "gsis_id"])
