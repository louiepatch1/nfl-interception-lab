import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

import capture_odds
from odds import COLUMNS
from weekly import credits_status, render_odds_credits

FAKE_KEY = "fake-secret-key-123"


class SaveCreditsTests(unittest.TestCase):
    def run_capture(self, path, rows, remaining, argv=("capture_odds.py",)):
        with patch.dict(os.environ, {"ODDS_API_KEY": FAKE_KEY}), \
                patch.object(capture_odds, "CREDITS_FILE", path), \
                patch.object(capture_odds, "read_schedule", return_value=pd.DataFrame()), \
                patch.object(capture_odds, "roster", return_value=pd.DataFrame()), \
                patch.object(capture_odds, "load_odds", return_value=pd.DataFrame(columns=COLUMNS)), \
                patch.object(capture_odds, "capture", return_value=(rows, remaining)) as fake, \
                patch("sys.argv", list(argv)), patch("builtins.print"):
            self.assertEqual(capture_odds.main(), 0)
        return fake

    def test_appends_a_line_even_when_no_quotes_were_captured(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "odds" / "api_credits.csv"
            self.run_capture(path, pd.DataFrame(columns=COLUMNS), "487")
            fake = self.run_capture(path, pd.DataFrame(columns=COLUMNS), "486", ("capture_odds.py", "--closing"))
            self.assertIn("within", fake.call_args.kwargs)
            saved = pd.read_csv(path)
            text = path.read_text()
        self.assertEqual(list(saved.columns), ["checked_at_utc", "credits_remaining"])
        self.assertEqual(saved.credits_remaining.tolist(), [487, 486])
        self.assertTrue(pd.to_datetime(saved.checked_at_utc, utc=True).notna().all())
        self.assertNotIn(FAKE_KEY, text)

    def test_no_key_means_no_api_call_and_no_line(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "api_credits.csv"
            with patch.dict(os.environ, {"ODDS_API_KEY": ""}), patch.object(capture_odds, "CREDITS_FILE", path), \
                    patch.object(capture_odds, "capture") as fake, patch("builtins.print"):
                capture_odds.main()
            fake.assert_not_called()
            self.assertFalse(path.exists())


class CreditsDisplayTests(unittest.TestCase):
    def credits(self, *rows):
        return pd.DataFrame(rows, columns=["checked_at_utc", "credits_remaining"])

    def test_shows_newest_credits_and_time(self):
        level, message = credits_status(self.credits(("2026-12-07T10:00:00Z", 420), ("2026-12-07T18:35:00Z", 412),
                                                     ("2026-12-06T09:00:00Z", 450)))
        self.assertEqual(level, "info")
        self.assertEqual(message, "Odds API credits left this month: 412 of 500 (checked 2026-12-07 18:35 UTC)")

    def test_warns_below_100_credits(self):
        level, message = credits_status(self.credits(("2026-12-07T18:35:00Z", 99)))
        self.assertEqual(level, "warning")
        self.assertTrue(message.startswith("Odds API credits left this month: 99 of 500 (checked 2026-12-07 18:35 UTC)"))
        self.assertIn("running low", message)
        self.assertIn("before the month resets", message)
        self.assertEqual(credits_status(self.credits(("2026-12-07T18:35:00Z", 100)))[0], "info")

    def test_no_file_says_not_checked(self):
        self.assertEqual(credits_status(None), ("info", "Credits not checked yet"))
        self.assertEqual(credits_status(self.credits()), ("info", "Credits not checked yet"))
        self.assertEqual(credits_status(self.credits(("2026-12-07T18:35:00Z", None))), ("info", "Credits not checked yet"))

    def test_render_uses_yellow_warning_only_when_low(self):
        with patch("weekly.st") as st:
            render_odds_credits(self.credits(("2026-12-07T18:35:00Z", 50)))
            st.warning.assert_called_once()
            st.caption.assert_not_called()
        with patch("weekly.st") as st:
            render_odds_credits(self.credits(("2026-12-07T18:35:00Z", 300)))
            st.caption.assert_called_once_with("Odds API credits left this month: 300 of 500 (checked 2026-12-07 18:35 UTC)")
            st.warning.assert_not_called()
        with patch("weekly.st") as st:
            render_odds_credits(None)
            st.caption.assert_called_once_with("Credits not checked yet")


if __name__ == "__main__":
    unittest.main()
