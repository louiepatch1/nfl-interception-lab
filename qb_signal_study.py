"""How much should the model trust a QB's own interception rate? (Reproduces DEVELOPMENT.md, 7 Dec 2026.)

1. Season-to-season reliability of QB interception rate per attempt (both seasons >= 250 attempts).
2. Variance split: observed spread minus binomial noise gives the true spread of QB skill, and the
   implied shrinkage (league rate x (1 - league rate) / true variance, in attempts).
3. Log loss for several QB shrinkage settings (kq) by protocol period. Settings are chosen on Tuning only.
4. Calibration by the QB's pre-game raw rate (Tuning + Validation), to check for bias against low- or high-rate QBs.
Usage: python qb_signal_study.py
"""

import pandas as pd

from data import load_player_stats, read_schedule, reconcile_appearances
from model import CONFIG, HISTORY_START, add_game_context, log_loss, replay


def main(last_season=2026):
    schedule = read_schedule()
    frames = [load_player_stats(season)[0] for season in range(HISTORY_START, last_season + 1)]
    appearances = reconcile_appearances(pd.concat(frames, ignore_index=True), schedule)
    starts = add_game_context(appearances.loc[appearances["Starter status"].eq("Starter")], schedule)

    seasons = starts.groupby(["player_id", "season"])[["attempts", "interceptions"]].sum().reset_index()
    seasons["rate"] = seasons.interceptions / seasons.attempts
    pairs = seasons.merge(seasons.assign(season=seasons.season - 1), on=["player_id", "season"], suffixes=("", "_next"))
    pairs = pairs.loc[pairs.attempts.ge(250) & pairs.attempts_next.ge(250)]
    league = pairs.interceptions.sum() / pairs.attempts.sum()
    noise = (league * (1 - league) / pairs.attempts).mean()
    true_var = max(pairs.rate.var() - noise, 1e-9)
    print(f"QB-season pairs: {len(pairs)}; correlation with next season: {pairs.rate.corr(pairs.rate_next):.3f}")
    print(f"League rate {league:.4f}; true QB spread (sd) {true_var ** 0.5:.4f}; implied shrinkage {league * (1 - league) / true_var:.0f} attempts")

    rows, base = [], None
    for kq in [400, 800, 1600, 3200, 6400, 1e9]:
        predictions = replay(starts, dict(CONFIG, kq=kq))
        base = predictions if kq == CONFIG["kq"] else base
        for period, sample in predictions.groupby("Period"):
            rows.append({"kq": kq, "Period": period, "Log loss": log_loss(sample.one_plus, sample.Probability).mean()})
    print(pd.DataFrame(rows).pivot(index="kq", columns="Period", values="Log loss").round(5).to_string())

    order = starts.season * 100 + starts.week
    raw = []
    for key, targets in starts.groupby(order):
        totals = starts.loc[order < key].groupby("player_id")[["interceptions", "attempts"]].sum()
        raw.append(targets[["season", "week", "player_id"]].assign(
            raw=targets.player_id.map(totals.interceptions) / targets.player_id.map(totals.attempts),
            prior_attempts=targets.player_id.map(totals.attempts)))
    check = base.merge(pd.concat(raw), on=["season", "week", "player_id"])
    check = check.loc[check.Period.isin(["Tuning", "Validation"]) & check.prior_attempts.ge(300)]
    check["Raw rate group"] = pd.qcut(check.raw, 5)
    print(check.groupby("Raw rate group", observed=True).agg(
        Starts=("one_plus", "size"), Predicted=("Probability", "mean"), Observed=("one_plus", "mean")).round(3).to_string())


if __name__ == "__main__":
    main()
