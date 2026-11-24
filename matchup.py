"""Weekly matchup features and chronological research forecasts."""

import pandas as pd


def matchup_estimates(history, matchups):
    """Estimate an interception conditional on the named QB starting."""
    league = history.one_plus.mean()
    result = matchups.copy()
    for key, label, prior in [("player_id", "QB", 20), ("opponent_team", "Defence", 40)]:
        stats = history.groupby(key).one_plus.agg(["count", "sum"])
        count = result[key].map(stats["count"]).fillna(0).astype(int)
        events = result[key].map(stats["sum"]).fillna(0)
        result[f"{label} starts"] = count
        result[f"{label} INT frequency"] = events.div(count.where(count.gt(0)))
        result[f"{label} smoothed"] = (events + prior * league) / (count + prior)
    result["League"] = league
    result["Model"] = (result["QB smoothed"] + result["Defence smoothed"]) / 2
    return result


def evaluate_matchups(starts, min_history=100):
    """Replay the fixed model using only completed starts in earlier season-weeks."""
    if "opponent_team" not in starts:
        return pd.DataFrame()
    pieces = []
    for (season, week), targets in starts.groupby(["season", "week"], sort=True):
        earlier = starts.season.lt(season) | (starts.season.eq(season) & starts.week.lt(week))
        history = starts.loc[earlier]
        if len(history) >= min_history:
            pieces.append(matchup_estimates(history, targets))
    return pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame()


def performance(predictions):
    rows = []
    for season, sample in [("Overall", predictions), *predictions.groupby("season")]:
        for model, probability in [
            ("QB + defence", sample.Model), ("Expanding league", sample.League),
            ("Constant 50%", 0.5),
        ]:
            rows.append({"Season": str(season), "Forecast": model, "Appearances": len(sample),
                         "Brier": ((sample.one_plus - probability) ** 2).mean()})
    return pd.DataFrame(rows)


def market_comparison(quotes, predictions, schedule):
    """Match the last eligible, two-sided quote for each sportsbook and start."""
    required = {"game_id", "player_id", "sportsbook", "quoted_at_utc", "over_decimal", "under_decimal"}
    if not required.issubset(quotes):
        raise ValueError("Missing CSV columns: " + ", ".join(sorted(required - set(quotes))))
    quotes = quotes.copy()
    keys = ["game_id", "player_id"]
    if not set(keys).issubset(predictions):
        raise ValueError("Player results lack game identifiers for market matching.")
    for field in ["over_decimal", "under_decimal"]:
        quotes[field] = pd.to_numeric(quotes[field], errors="coerce")
    valid_prices = quotes[["over_decimal", "under_decimal"]].gt(1).all(axis=1)
    valid_prices &= quotes[["over_decimal", "under_decimal"]].lt(float("inf")).all(axis=1)
    timestamps = quotes.quoted_at_utc.astype("string")
    explicit_zone = timestamps.str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$", na=False)
    quotes["quoted_at_utc"] = pd.to_datetime(timestamps.where(explicit_zone), format="ISO8601", utc=True, errors="coerce")
    games = schedule[["game_id", "gameday", "gametime"]].drop_duplicates("game_id", keep=False)
    kickoff = pd.to_datetime(games.gameday + " " + games.gametime, errors="coerce")
    games = games.assign(kickoff=kickoff.dt.tz_localize("America/New_York", ambiguous="NaT", nonexistent="NaT"))
    eligible = quotes.loc[valid_prices & quotes.sportsbook.notna()].merge(
        games[["game_id", "kickoff"]], on="game_id"
    )
    eligible = eligible.loc[eligible.quoted_at_utc.lt(eligible.kickoff)].copy()
    quote_key = keys + ["sportsbook", "quoted_at_utc"]
    eligible = eligible.drop_duplicates().drop_duplicates(quote_key, keep=False)
    eligible = eligible.sort_values("quoted_at_utc").drop_duplicates(keys + ["sportsbook"], keep="last")
    matched = eligible.merge(predictions[keys + ["one_plus", "Model", "League"]], on=keys, validate="many_to_one")
    over, under = 1 / matched.over_decimal, 1 / matched.under_decimal
    matched["Market"] = over / (over + under)
    for name in ["Market", "Model", "League"]:
        matched[f"{name} Brier"] = (matched[name] - matched.one_plus) ** 2
    return matched
