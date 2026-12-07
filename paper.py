"""Prospective record: score frozen forecasts and paper-trade the value flags (no real bets).

Forecasts come from data/ledger/forecasts.csv, written before kickoff. Prices come from the saved
odds (latest quote per book before kickoff). Outcomes come from nflverse after the game.
Settlement: a QB who attempted at least one pass settles on whether he threw an interception;
a QB who did not attempt a pass is void (stake returned), as most books void player props.
"""

from pathlib import Path

import numpy as np
import pandas as pd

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


def load_ledger(path=LEDGER):
    if not Path(path).exists():
        return pd.DataFrame()
    return pd.read_csv(path, dtype={"game_id": str, "player_id": str})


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
