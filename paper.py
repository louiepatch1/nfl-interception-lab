"""Prospective record: score frozen forecasts and paper-trade the value flags (no real bets).

Forecasts come from data/ledger/forecasts.csv, written before kickoff. Prices come from the saved
odds (latest quote per book before kickoff). Outcomes come from nflverse after the game.
Settlement: a QB who attempted at least one pass settles on whether he threw an interception;
a QB who did not attempt a pass is void (stake returned), as most books void player props.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from datastore import read_saved_csv

LEDGER = Path(__file__).resolve().parent / "data" / "ledger" / "forecasts.csv"
VALUE_THRESHOLD = 0.05  # expected return per £1 needed before a price is labelled value


def value_check(probability, best_over, best_under, threshold=VALUE_THRESHOLD):
    """Compare the model with the best price on each side.

    Expected return per £1 = model probability × decimal price − 1. A side is labelled value only
    when that return is at least the threshold, leaving room for model error.
    """
    if pd.isna(probability) or (pd.isna(best_over) and pd.isna(best_under)):
        return None, None
    over = probability * best_over - 1 if pd.notna(best_over) else float("-inf")
    under = (1 - probability) * best_under - 1 if pd.notna(best_under) else float("-inf")
    side, edge = ("Over", over) if over >= under else ("Under", under)
    if edge >= threshold:
        return f"Value: {side.lower()} 0.5 at {best_over if side == 'Over' else best_under:.2f}", edge
    return "No value", edge


def load_ledger(path=LEDGER, remote=False):
    """Frozen forecasts. remote=True reads the newest copy from the data branch (see datastore.py)."""
    dtype = {"game_id": str, "player_id": str}
    if remote:
        frame = read_saved_csv("data/ledger/forecasts.csv", path, dtype=dtype)
        return pd.DataFrame() if frame is None else frame
    if not Path(path).exists():
        return pd.DataFrame()
    return pd.read_csv(path, dtype=dtype)


def latest_forecasts(ledger, kickoffs):
    """Last forecast frozen before kickoff for each QB-game."""
    if ledger.empty:
        return ledger
    frame = ledger.merge(kickoffs, on="game_id")
    frame["frozen"] = pd.to_datetime(frame.frozen_at_utc, utc=True, errors="coerce")
    frame = frame.loc[frame.frozen.lt(frame.kickoff) & frame.player_id.notna()]
    return frame.sort_values("frozen").drop_duplicates(["game_id", "player_id"], keep="last")


def settle(forecasts, appearances):
    """Attach outcomes: 1/0 if the QB attempted a pass that week, void otherwise; pending if not yet played."""
    if forecasts.empty:
        return forecasts.assign(Result=pd.Series(dtype=str), one_plus=pd.Series(dtype=float))
    played = appearances[["season", "week", "team", "player_id", "interceptions"]].drop_duplicates(
        ["season", "week", "team", "player_id"])
    frame = forecasts.merge(played.rename(columns={"team": "Team"}), on=["season", "week", "Team", "player_id"], how="left")
    team_played = appearances.groupby(["season", "week", "team"]).size().rename("team_rows").reset_index()
    frame = frame.merge(team_played.rename(columns={"team": "Team"}), on=["season", "week", "Team"], how="left")
    frame["one_plus"] = frame.interceptions.gt(0).astype(float).where(frame.interceptions.notna())
    frame["Result"] = np.where(frame.interceptions.notna(), np.where(frame.one_plus.eq(1), "1+ INT", "No INT"),
                               np.where(frame.team_rows.notna(), "Void (did not play)", "Pending"))
    return frame.drop(columns=["team_rows"])


def _logloss(y, p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def forecast_scores(settled, market=None):
    """Log loss and Brier on settled QB-games, for the model, the market (where priced) and 50%."""
    done = settled.loc[settled.Result.isin(["1+ INT", "No INT"])].copy()
    if done.empty:
        return pd.DataFrame()
    if market is not None and not market.empty:
        done = done.merge(market[["game_id", "player_id", "Market P(1+ INT)"]], on=["game_id", "player_id"], how="left")
    rows = []
    samples = [("All settled", done, ["P(1+ INT)"])]
    if "Market P(1+ INT)" in done:
        priced = done.dropna(subset=["Market P(1+ INT)"])
        samples.append(("With market price", priced, ["P(1+ INT)", "Market P(1+ INT)"]))
    for label, sample, forecasts in samples:
        if sample.empty:
            continue
        y = sample.one_plus.to_numpy(float)
        for name in forecasts + ["Constant 50%"]:
            p = np.full(len(y), 0.5) if name == "Constant 50%" else sample[name].to_numpy(float)
            rows.append({"Sample": label, "Forecast": {"P(1+ INT)": "Model", "Market P(1+ INT)": "Market (no-vig)"}.get(name, name),
                         "QB-games": len(y), "Log loss": _logloss(y, p).mean(), "Brier": ((y - p) ** 2).mean()})
    return pd.DataFrame(rows)


def paper_bets(settled, market, threshold=VALUE_THRESHOLD):
    """Flat £1 paper stake on every value flag, at the best saved pre-kickoff price on the flagged side."""
    if settled.empty or market is None or market.empty:
        return pd.DataFrame()
    frame = settled.merge(market[["game_id", "player_id", "Best over price", "Best under price"]],
                          on=["game_id", "player_id"], how="inner")
    rows = []
    for row in frame.to_dict("records"):
        label, edge = value_check(row["P(1+ INT)"], row["Best over price"], row["Best under price"], threshold)
        if not label or not label.startswith("Value"):
            continue
        side = "Over" if "over" in label else "Under"
        price = row["Best over price"] if side == "Over" else row["Best under price"]
        result = row["Result"]
        void = result.startswith("Void")
        if result in ("1+ INT", "No INT"):
            won = row["one_plus"] == 1 if side == "Over" else row["one_plus"] == 0
            profit = price - 1 if won else -1.0
        else:
            profit = 0.0 if void else np.nan
        rows.append({"season": row["season"], "week": row["week"], "Kickoff": row["Kickoff"], "QB": row["QB"],
                     "Bet": f"{side} 0.5", "Price": price, "Model expected return": edge, "Result": result,
                     "Stake": 0.0 if void else 1.0, "Profit": profit})
    return pd.DataFrame(rows).sort_values("Kickoff") if rows else pd.DataFrame()


def paper_summary(bets, draws=2000, seed=0):
    """Totals, return on stake with a week-clustered 95% interval, and the largest drawdown."""
    settled = bets.loc[bets.Profit.notna() & bets.Stake.gt(0)] if not bets.empty else bets
    if settled.empty:
        return {}
    weeks = settled.groupby(["season", "week"]).agg(stake=("Stake", "sum"), profit=("Profit", "sum"))
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(weeks), (draws, len(weeks)))
    roi = weeks.profit.to_numpy()[picks].sum(axis=1) / weeks.stake.to_numpy()[picks].sum(axis=1)
    running = settled.Profit.cumsum()
    return {
        "Bets settled": int(len(settled)), "Pending": int(bets.Profit.isna().sum()),
        "Voids": int(bets.Result.str.startswith("Void").sum()), "Staked (£)": float(settled.Stake.sum()),
        "Profit (£)": float(settled.Profit.sum()), "Return on stake": float(settled.Profit.sum() / settled.Stake.sum()),
        "95% interval low": float(np.percentile(roi, 2.5)), "95% interval high": float(np.percentile(roi, 97.5)),
        "Largest drawdown (£)": float((running.cummax().clip(lower=0) - running).max()),
    }


def _novig_median(quotes):
    """Median no-margin P(1+ INT) and best prices per QB-game, from one quote per book."""
    over, under = 1 / quotes.over_decimal, 1 / quotes.under_decimal
    quotes = quotes.assign(novig=over / (over + under))
    return quotes.groupby(["game_id", "player_id"]).agg(
        p=("novig", "median"), best_over=("over_decimal", "max"), best_under=("under_decimal", "max"),
        books=("sportsbook", "nunique"), seen=("captured", "max")).reset_index()


def first_forecasts(ledger, kickoffs):
    """Earliest forecast frozen before kickoff for each QB-game: the first moment it could have been acted on."""
    if ledger.empty:
        return ledger
    frame = ledger.merge(kickoffs, on="game_id")
    frame["frozen"] = pd.to_datetime(frame.frozen_at_utc, utc=True, errors="coerce")
    frame = frame.loc[frame.frozen.lt(frame.kickoff) & frame.player_id.notna()]
    return frame.sort_values("frozen").drop_duplicates(["game_id", "player_id"], keep="first")


def price_movement(forecasts, odds, kickoffs, tolerance=pd.Timedelta(minutes=30), closing_window=pd.Timedelta(hours=3)):
    """Market price when each forecast was frozen versus the closing price just before kickoff.

    forecasts: one row per QB-game with frozen (timestamp) and P(1+ INT) (use first_forecasts).
    The opening price is each book's latest 0.5-line quote captured by the freeze time plus tolerance (the
    workflow freezes and then captures in the same run). The closing price is each book's latest quote captured
    within closing_window before kickoff, and later than the opening snapshot. Without both, the row is skipped.

    Columns: Opening market P, Closing market P, Move towards model (probability points, positive when the
    market moved the way the model disagreed), and for value flags at the opening best price, Closing line value
    = opening price × closing no-margin probability of that side − 1.
    """
    empty = pd.DataFrame(columns=["season", "week", "game_id", "player_id", "QB", "Model P", "Opening market P",
                                  "Closing market P", "Move towards model", "Value flag", "Closing line value"])
    if forecasts.empty or odds is None or odds.empty:
        return empty
    quotes = odds.loc[pd.to_numeric(odds.point, errors="coerce").eq(0.5)].dropna(subset=["game_id", "player_id"]).copy()
    quotes["captured"] = pd.to_datetime(quotes.captured_at_utc, utc=True, errors="coerce")
    quotes = quotes.merge(kickoffs, on="game_id")
    quotes = quotes.loc[quotes.captured.lt(quotes.kickoff)]
    keys = forecasts[["game_id", "player_id", "frozen"]]
    opening = quotes.merge(keys, on=["game_id", "player_id"])
    opening = opening.loc[opening.captured.le(opening.frozen + tolerance)]
    opening = _novig_median(opening.sort_values("captured").drop_duplicates(["game_id", "player_id", "sportsbook"], keep="last"))
    closing = quotes.loc[quotes.captured.ge(quotes.kickoff - closing_window)]
    closing = _novig_median(closing.sort_values("captured").drop_duplicates(["game_id", "player_id", "sportsbook"], keep="last"))
    frame = forecasts.merge(opening, on=["game_id", "player_id"]).merge(
        closing[["game_id", "player_id", "p", "seen"]], on=["game_id", "player_id"], suffixes=("", "_close"))
    frame = frame.loc[frame.seen_close.gt(frame.seen)]
    if frame.empty:
        return empty
    model = frame["P(1+ INT)"].to_numpy(float)
    direction = np.sign(model - frame.p.to_numpy(float))
    rows = []
    for row, sign in zip(frame.to_dict("records"), direction):
        label, _ = value_check(row["P(1+ INT)"], row["best_over"], row["best_under"])
        flag, clv = "No value", np.nan
        if label and label.startswith("Value"):
            over = "over" in label
            flag = "Over 0.5" if over else "Under 0.5"
            clv = row["best_over"] * row["p_close"] - 1 if over else row["best_under"] * (1 - row["p_close"]) - 1
        rows.append({"season": row["season"], "week": row["week"], "game_id": row["game_id"], "player_id": row["player_id"],
                     "QB": row["QB"], "Model P": row["P(1+ INT)"], "Opening market P": row["p"],
                     "Closing market P": row["p_close"], "Move towards model": (row["p_close"] - row["p"]) * sign,
                     "Value flag": flag, "Closing line value": clv})
    return pd.DataFrame(rows)


def movement_summary(moves, draws=2000, seed=0):
    """Average move towards the model and average closing line value of flags, with week-resampled 95% intervals."""
    if moves.empty:
        return {}
    rng = np.random.default_rng(seed)

    def interval(frame, column):
        frame = frame.dropna(subset=[column])
        if frame.empty:
            return np.nan, np.nan, np.nan, 0
        weeks = frame.groupby(["season", "week"])[column].agg(["sum", "count"])
        picks = rng.integers(0, len(weeks), (draws, len(weeks)))
        means = weeks["sum"].to_numpy()[picks].sum(axis=1) / weeks["count"].to_numpy()[picks].sum(axis=1)
        return frame[column].mean(), np.percentile(means, 2.5), np.percentile(means, 97.5), len(frame)

    move, move_low, move_high, n = interval(moves, "Move towards model")
    clv, clv_low, clv_high, flags = interval(moves, "Closing line value")
    moved = moves["Move towards model"]
    return {"QB-games": n, "Average move towards model": move, "Move 95% low": move_low, "Move 95% high": move_high,
            "Share moved towards model": float(moved.gt(0).mean()), "Share moved away": float(moved.lt(0).mean()),
            "Flags": flags, "Average closing line value": clv, "CLV 95% low": clv_low, "CLV 95% high": clv_high}


def blend_weight(settled, market, grid=np.linspace(0, 1, 21), draws=1000, seed=0):
    """How much weight on the model, against the no-margin market, would have forecast best so far.

    Tries P = w × model + (1 − w) × market for each w in grid on settled, priced QB-games, and picks the w
    with the lowest log loss. The 95% interval comes from resampling whole weeks. w near 0 means the
    model adds nothing to the market; this is the w used by the cautious acca value.
    """
    if settled.empty or market is None or market.empty:
        return {}
    done = settled.loc[settled.Result.isin(["1+ INT", "No INT"])].merge(
        market[["game_id", "player_id", "Market P(1+ INT)"]], on=["game_id", "player_id"]).dropna(subset=["Market P(1+ INT)"])
    if done.empty:
        return {}
    y = done.one_plus.to_numpy(float)
    model, mkt = done["P(1+ INT)"].to_numpy(float), done["Market P(1+ INT)"].to_numpy(float)
    losses = np.array([_logloss(y, w * model + (1 - w) * mkt) for w in grid])  # grid × games
    best = grid[losses.mean(axis=1).argmin()]
    week_keys = done.groupby(["season", "week"]).ngroup().to_numpy()
    weeks = np.unique(week_keys)
    per_week = np.stack([losses[:, week_keys == k].sum(axis=1) for k in weeks], axis=1)  # grid × weeks
    counts = np.array([(week_keys == k).sum() for k in weeks])
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(weeks), (draws, len(weeks)))
    boot = np.array([grid[(per_week[:, p].sum(axis=1) / counts[p].sum()).argmin()] for p in picks])
    return {"QB-games": len(y), "Weeks": len(weeks), "Best model weight": float(best),
            "95% low": float(np.percentile(boot, 2.5)), "95% high": float(np.percentile(boot, 97.5)),
            "Log loss at best weight": float(losses.mean(axis=1).min()),
            "Log loss model only": float(losses[-1].mean()), "Log loss market only": float(losses[0].mean())}
