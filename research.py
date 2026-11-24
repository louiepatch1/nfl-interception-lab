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
