import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from datastore import DEFAULT_DATA_URL, read_saved_csv
from odds import COLUMNS, load_odds
from paper import load_ledger


class DataStoreTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.local = Path(folder.name) / "forecasts.csv"
        pd.DataFrame({"game_id": ["local"]}).to_csv(self.local, index=False)

    def test_reads_the_data_branch_copy_first(self):
        remote = pd.DataFrame({"game_id": ["remote"]})
        with patch.dict(os.environ, {}, clear=False), patch("datastore.pd.read_csv", return_value=remote) as read:
            os.environ.pop("NFL_LAB_DATA_URL", None)
            frame = read_saved_csv("data/ledger/forecasts.csv", self.local)
        self.assertEqual(frame.game_id.tolist(), ["remote"])
        self.assertEqual(read.call_args.args[0], DEFAULT_DATA_URL + "data/ledger/forecasts.csv")

    def test_falls_back_to_the_bundled_copy_when_offline(self):
        real_read = pd.read_csv

        def offline(source, **kwargs):
            if str(source).startswith("https://"):
                raise OSError("offline")
            return real_read(source, **kwargs)

        with patch("datastore.pd.read_csv", side_effect=offline):
            frame = read_saved_csv("data/ledger/forecasts.csv", self.local)
        self.assertEqual(frame.game_id.tolist(), ["local"])

    def test_empty_url_uses_only_the_bundled_copy(self):
        with patch.dict(os.environ, {"NFL_LAB_DATA_URL": ""}):
            frame = read_saved_csv("data/ledger/forecasts.csv", self.local)
            self.assertEqual(frame.game_id.astype(str).tolist(), ["local"])
            self.assertIsNone(read_saved_csv("data/ledger/forecasts.csv", self.local.with_name("missing.csv")))

    def test_loaders_return_empty_tables_when_nothing_is_available(self):
        with patch.dict(os.environ, {"NFL_LAB_DATA_URL": ""}):
            missing = self.local.with_name("missing.csv")
            self.assertTrue(load_ledger(missing, remote=True).empty)
            self.assertEqual(list(load_odds(missing, remote=True).columns), COLUMNS)


if __name__ == "__main__":
    unittest.main()
