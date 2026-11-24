"""Reproduce the starter coverage and weekly baseline using nflverse data."""

import argparse
from pathlib import Path

import pandas as pd

from data import load_player_stats, prepare_player_stats, read_schedule, reconcile_appearances, starter_coverage
from matchup import evaluate_matchups, performance
from research import chronological_baseline, paired_baseline_scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seasons", nargs="+", type=int)
    parser.add_argument("--snapshot", type=Path, help="Directory containing games.csv and YEAR.parquet files")
    args = parser.parse_args()
    seasons = sorted(set(args.seasons))
    if args.snapshot:
        schedule = pd.read_csv(args.snapshot / "games.csv")
        frames = [
            prepare_player_stats(pd.read_parquet(args.snapshot / f"{season}.parquet"), season)
            for season in seasons
        ]
    else:
        schedule = read_schedule()
        frames = [load_player_stats(season)[0] for season in seasons]

    appearances = reconcile_appearances(pd.concat(frames, ignore_index=True), schedule)
    coverage, issues = starter_coverage(appearances, schedule, seasons)
    print(coverage.to_string(index=False))
    if not issues.empty:
        print(issues.groupby(["Diagnostic", "Qualifying QBs"]).size().rename("Team games").to_string())
    matched = appearances["Starter status"].eq("Starter")
    inferred = appearances["Reconciled status"].eq("Inferred starter")
    rows = []
    for name, cohort in [
        ("All appearances", appearances),
        ("Schedule-matched", appearances.loc[matched]),
        ("Schedule-matched + inferred", appearances.loc[matched | inferred]),
    ]:
        weeks = chronological_baseline(cohort)
        held_out = weeks["count"].sum()
        rows.append({
            "Cohort": name,
            "Appearances": len(cohort),
            "Held out": held_out,
            "Brier": weeks["Squared error total"].sum() / held_out if held_out else None,
            "Constant 50% Brier": 0.25 if held_out else None,
        })
    print(pd.DataFrame(rows).to_string(index=False))
    print("Cohorts use their own evaluation rows and warm-up windows.")
    print("\nBaseline comparison on shared schedule-matched outcomes")
    paired = paired_baseline_scores(appearances)
    print(paired.to_string(index=False) if not paired.empty else "Insufficient shared evaluation history.")
    predictions = evaluate_matchups(appearances.loc[matched])
    print("\nChronological matchup model performance")
    print(performance(predictions).to_string(index=False) if not predictions.empty else "Insufficient matchup history.")


if __name__ == "__main__":
    main()
