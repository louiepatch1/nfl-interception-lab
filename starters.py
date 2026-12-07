"""How likely a team's incumbent quarterback is to start, from official injury reports.

The incumbent is the QB who started the team's previous game that season. History shows how often
an incumbent with each injury designation started the next game.
"""

import pandas as pd

TEAM_ALIASES = {"OAK": "LV", "SD": "LAC", "STL": "LA"}
CATEGORIES = ["Out", "Doubtful", "Questionable", "Not listed, missed practice", "Not listed"]


def normalise_teams(frame, column="team"):
    return frame.assign(**{column: frame[column].replace(TEAM_ALIASES)})


def injury_category(report_status, practice_status=None):
    if report_status in ("Out", "Doubtful", "Questionable"):
        return report_status
    if isinstance(practice_status, str) and practice_status.lower().startswith("did not"):
        return "Not listed, missed practice"
    return "Not listed"


def incumbent_outcomes(starts, injuries):
    """One row per team-game after the first: incumbent, his injury category and whether he started."""
    games = normalise_teams(starts)[["season", "week", "team", "player_id"]].sort_values(["season", "team", "week"])
    games["incumbent"] = games.groupby(["season", "team"]).player_id.shift(1)
    games = games.dropna(subset=["incumbent"])
    games["started"] = games.player_id.eq(games.incumbent).astype(int)
    report = normalise_teams(injuries).rename(columns={"gsis_id": "incumbent"})
    games = games.merge(report[["season", "week", "team", "incumbent", "report_status", "practice_status"]],
                        on=["season", "week", "team", "incumbent"], how="left")
    games["Injury category"] = [injury_category(r, p) for r, p in zip(games.report_status, games.practice_status)]
    return games


def start_rates(outcomes):
    """Share of incumbents who started, per injury category, smoothed with one start and one non-start."""
    table = outcomes.groupby("Injury category").started.agg(["count", "sum"]).reindex(CATEGORIES, fill_value=0)
    table["Chance of starting"] = (table["sum"] + 1) / (table["count"] + 2)
    return table.rename(columns={"count": "Incumbent games", "sum": "Started"}).rename_axis("Injury category").reset_index()


def validate_start_rates(outcomes, holdout_season):
    """Brier score of the category rates on a held-out season, versus one overall rate."""
    train = outcomes.loc[outcomes.season.lt(holdout_season)]
    test = outcomes.loc[outcomes.season.eq(holdout_season)]
    if train.empty or test.empty:
        return pd.DataFrame()
    rates = start_rates(train).set_index("Injury category")["Chance of starting"]
    by_category = test["Injury category"].map(rates)
    overall = train.started.mean()
    return pd.DataFrame([
        {"Forecast": "By injury category", "Team games": len(test), "Brier": ((by_category - test.started) ** 2).mean()},
        {"Forecast": "One overall rate", "Team games": len(test), "Brier": ((overall - test.started) ** 2).mean()},
    ])
