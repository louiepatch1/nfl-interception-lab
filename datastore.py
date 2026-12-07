"""Where the app reads its saved research records (frozen forecasts and odds snapshots).

GitHub Actions saves new records to the repository's `data` branch, so that `main` can stay
protected and only change through reviewed pull requests. The deployed app reads the newest
copies from that branch. If GitHub cannot be reached, it falls back to the copies bundled with
the app, which may be older.

Set the environment variable NFL_LAB_DATA_URL to an empty string to use only the bundled copies.
"""
import os
from pathlib import Path

import pandas as pd

DEFAULT_DATA_URL = "https://raw.githubusercontent.com/louiepatch1/nfl-interception-lab/data/"


def read_saved_csv(relative_path, local_path, **kwargs):
    """The data-branch copy of a saved CSV, else the bundled copy, else None."""
    base = os.environ.get("NFL_LAB_DATA_URL", DEFAULT_DATA_URL)
    if base:
        try:
            return pd.read_csv(base + relative_path, **kwargs)
        except Exception:
            pass
    if Path(local_path).exists():
        return pd.read_csv(local_path, **kwargs)
    return None
