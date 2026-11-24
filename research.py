"""Chronological interception research calculations."""

import pandas as pd


def chronological_baseline(appearances, min_history=100):
    """Predict each season-week with the empirical rate from strictly earlier weeks."""
    if min_history < 1:
        raise ValueError("Minimum history must be positive")
    weeks = (
        appearances.groupby(["season", "week"]).one_plus
        .agg(["sum", "count"]).reset_index().sort_values(["season", "week"])
    )
    weeks["Prior observations"] = weeks["count"].cumsum().shift(1, fill_value=0)
    weeks["Prior events"] = weeks["sum"].cumsum().shift(1, fill_value=0)
    weeks = weeks.loc[weeks["Prior observations"].ge(min_history)].copy()
    weeks["Baseline"] = weeks["Prior events"] / weeks["Prior observations"]
    weeks["Observed frequency"] = weeks["sum"] / weeks["count"]
    weeks["Squared error total"] = (
        weeks["sum"] * (1 - weeks["Baseline"]) ** 2
        + (weeks["count"] - weeks["sum"]) * weeks["Baseline"] ** 2
    )
    return weeks

def baseline_calibration(weeks):
    """Compare forecast and observed frequencies, weighted by held-out appearances."""
    bins = [index / 10 for index in range(11)]
    bands = pd.cut(weeks["Baseline"], bins, include_lowest=True)
    totals = weeks.assign(
        forecast_total=weeks["Baseline"] * weeks["count"],
        band=bands,
    ).groupby("band", observed=True).agg(
        appearances=("count", "sum"),
        events=("sum", "sum"),
        forecast_total=("forecast_total", "sum"),
    )
    return pd.DataFrame({
        "Forecast band": [f"{max(0, interval.left):.0%}–{interval.right:.0%}" for interval in totals.index],
        "Held-out appearances": totals.appearances.to_numpy(),
        "Mean forecast": (totals.forecast_total / totals.appearances).to_numpy(),
        "Observed frequency": (totals.events / totals.appearances).to_numpy(),
    })


def paired_baseline_scores(appearances, min_history=100):
    """Score each training cohort on the same schedule-matched appearances."""
    if min_history < 1:
        raise ValueError("Minimum history must be positive")
    keys = ["season", "week"]
    matched = appearances["Starter status"].eq("Starter")
    inferred = appearances["Reconciled status"].eq("Inferred starter")
    targets = appearances.loc[matched].groupby(keys).one_plus.agg(["sum", "count"])
    calendar = appearances.groupby(keys, sort=True).size().index
    prior_rates = {}
    for name, training in [
        ("All appearances", appearances),
        ("Schedule-matched", appearances.loc[matched]),
        ("Schedule-matched + inferred", appearances.loc[matched | inferred]),
    ]:
        weekly = training.groupby(keys).one_plus.agg(["sum", "count"])
        prior = weekly.reindex(calendar, fill_value=0).cumsum().shift(1, fill_value=0)
        prior_rates[name] = prior["sum"].div(prior["count"].where(prior["count"].ge(min_history)))
    forecasts = pd.DataFrame(prior_rates).reindex(targets.index).dropna()
    targets = targets.reindex(forecasts.index)
    if targets.empty:
        return pd.DataFrame(columns=["Evaluation season", "Training cohort", "Held-out appearances", "Brier", "Difference vs 50%"])
    forecasts["Constant 50%"] = 0.5
    losses = (
        forecasts.rsub(1).pow(2).mul(targets["sum"], axis=0)
        + forecasts.pow(2).mul(targets["count"] - targets["sum"], axis=0)
    )
    sample_sizes = targets["count"].groupby(level="season").sum()
    seasonal = losses.groupby(level="season").sum().div(sample_sizes, axis=0)
    scores = []
    for season, rates in [("All selected", losses.sum() / sample_sizes.sum()), *seasonal.iterrows()]:
        count = sample_sizes.sum() if season == "All selected" else sample_sizes.loc[season]
        for name, score in rates.items():
            scores.append({
                "Evaluation season": str(season), "Training cohort": name,
                "Held-out appearances": int(count), "Brier": score,
                "Difference vs 50%": score - 0.25,
            })
    return pd.DataFrame(scores)
