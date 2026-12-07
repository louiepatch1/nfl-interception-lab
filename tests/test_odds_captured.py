import unittest

import pandas as pd

from odds import COLUMNS
from weekly import odds_captured_line


class OddsCapturedLineTests(unittest.TestCase):
    def test_shows_newest_quote_time_in_utc(self):
        odds = pd.DataFrame({"quoted_at_utc": ["2026-12-05T14:00:00Z", "2026-12-06T18:30:00Z", "2026-12-06T09:15:00Z"]})
        self.assertEqual(odds_captured_line(odds), "Odds last captured: 2026-12-06 18:30 UTC")

    def test_converts_offset_times_to_utc(self):
        odds = pd.DataFrame({"quoted_at_utc": ["2026-12-06T13:30:00-05:00"]})
        self.assertEqual(odds_captured_line(odds), "Odds last captured: 2026-12-06 18:30 UTC")

    def test_no_saved_odds(self):
        self.assertEqual(odds_captured_line(pd.DataFrame(columns=COLUMNS)), "No odds captured yet")
        self.assertEqual(odds_captured_line(None), "No odds captured yet")
        self.assertEqual(odds_captured_line(pd.DataFrame({"quoted_at_utc": [None, "not a time"]})), "No odds captured yet")


if __name__ == "__main__":
    unittest.main()
