"""Choose model settings on the 2020-2024 tuning period only (see EVALUATION_PROTOCOL.md).

Loads player data through 2024 only, so later outcomes cannot influence the choice.
Usage: python tune_model.py [--snapshot DIR]
"""

import argparse
import itertools
from pathlib import Path

import pandas as pd

from data import load_player_stats, prepare_player_stats, read_schedule, reconcile_appearances
from model import HISTORY_START, TUNING, add_game_context, log_loss, replay

GRID = {"kq": [400, 800, 1600, 3200], "kd": [1200, 2400, 4800], "ka": [8, 16], "decay": [0.3, 0.6, 1.0], "g": [0.01, 0.02]}


def tuning_starts(snapshot=None):
    seasons = range(HISTORY_START, TUNING[1] + 1)
    if snapshot:
        schedule = pd.read_csv(snapshot / "games.csv")
        frames = [prepare_player_stats(pd.read_parquet(snapshot / f"{s}.parquet"), s) for s in seasons]
    else:
        schedule = read_schedule()
        frames = [load_player_stats(s)[0] for s in seasons]
    appearances = reconcile_appearances(pd.concat(frames, ignore_index=True), schedule)
    starts = appearances.loc[appearances["Starter status"].eq("Starter")]
    return add_game_context(starts.loc[starts.season.le(TUNING[1])], schedule)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path)
    args = parser.parse_args()
    starts = tuning_starts(args.snapshot)
    results = []
    for values in itertools.product(*GRID.values()):
        config = dict(zip(GRID, values), recent=16)
        predictions = replay(starts, config)
        results.append({**config, "starts": len(predictions),
                        "log_loss": log_loss(predictions.one_plus, predictions.Probability).mean()})
    table = pd.DataFrame(results).sort_values("log_loss")
    print(table.head(15).to_string(index=False))


if __name__ == "__main__":
    main()
