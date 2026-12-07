import os
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import pandas as pd

import capture_odds
import weekly
from odds import COLUMNS, capture, load_credits, save_credits
from weekly import credits_status, render_credits

SECRET = "fake-secret-key-123"


class SaveCreditsTests(unittest.TestCase):
    def test_appends_one_line_per_call_with_a_single_header(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "odds" / "api_credits.csv"
            save_credits("480", datetime(2026, 12, 6, 18, 30, tzinfo=timezone.utc), path=path)
            save_credits("479", datetime(2026, 12, 7, 9, 5, tzinfo=timezone.utc), path=path)
            saved = load_credits(path)
        self.assertEqual(list(saved.columns), ["checked_at_utc", "credits_remaining"])
        self.assertEqual(saved.checked_at_utc.tolist(), ["2026-12-06T18:30:00Z", "2026-12-07T09:05:00Z"])
        self.assertEqual(saved.credits_remaining.tolist(), [480, 479])

    def test_no_file_loads_as_none(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertIsNone(load_credits(Path(folder) / "api_credits.csv"))


class CaptureRunTests(unittest.TestCase):
    """capture_odds.main() with the API call faked: every run that reaches the API saves a credits line."""

    def run_main(self, path, argv):
        fake_capture = lambda *args, **kwargs: (pd.DataFrame(columns=COLUMNS), "123")
        with patch.dict(os.environ, {"ODDS_API_KEY": SECRET}), \
                patch.object(capture_odds.sys, "argv", ["capture_odds.py", *argv]), \
                patch.object(capture_odds, "capture", side_effect=fake_capture) as faked, \
                patch.object(capture_odds, "read_schedule", return_value=pd.DataFrame()), \
                patch.object(capture_odds, "roster", return_value=pd.DataFrame()), \
                patch.object(capture_odds, "load_odds", return_value=pd.DataFrame(columns=COLUMNS)), \
                patch.object(capture_odds, "save_credits", side_effect=lambda r, now: save_credits(r, now, path=path)):
            self.assertEqual(capture_odds.main(), 0)
        self.assertEqual(faked.call_count, 1)

    def test_normal_and_closing_runs_save_a_line_even_with_no_quotes(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "api_credits.csv"
            self.run_main(path, [])
            self.run_main(path, ["--closing"])
            text = path.read_text()
            saved = load_credits(path)
        self.assertEqual(saved.credits_remaining.tolist(), [123, 123])
        self.assertTrue(pd.to_datetime(saved.checked_at_utc, utc=True).notna().all())
        self.assertNotIn(SECRET, text)

    def test_capture_reports_last_balance_when_a_later_request_fails(self):
        class Reply:
            def __init__(self, body, remaining, ok=True):
                self.body, self.status_code, self.headers, self.ok = body, 200 if ok else 500, \
                    {"x-requests-remaining": remaining}, ok

            def json(self):
                return self.body

            def raise_for_status(self):
                if not self.ok:
                    raise RuntimeError("HTTP 500")

        events = [dict(id=name, commence_time="2026-12-13T18:00:00Z") for name in ("first", "second")]

        def get(url, params, timeout):
            if url.endswith("/events"):
                return Reply(events, "300")
            if "/first/" in url:
                return Reply(dict(events[0], bookmakers=[]), "299")
            raise TimeoutError("timed out")

        with self.assertRaises(TimeoutError) as raised:
            capture(SECRET, pd.DataFrame(), pd.DataFrame(columns=["player_id", "player_name", "team"]), now=datetime(2026, 12, 10, 19, tzinfo=timezone.utc), get=get)
        self.assertEqual(raised.exception.credits_remaining, "299")

    def test_failed_run_still_saves_the_balance_it_saw(self):
        failure = TimeoutError("timed out")
        failure.credits_remaining = "299"
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "api_credits.csv"
            with patch.dict(os.environ, {"ODDS_API_KEY": SECRET}), \
                    patch.object(capture_odds.sys, "argv", ["capture_odds.py"]), \
                    patch.object(capture_odds, "capture", side_effect=failure), \
                    patch.object(capture_odds, "read_schedule", return_value=pd.DataFrame()), \
                    patch.object(capture_odds, "roster", return_value=pd.DataFrame()), \
                    patch.object(capture_odds, "save_credits", side_effect=lambda r, now: save_credits(r, now, path=path)):
                with self.assertRaises(TimeoutError):
                    capture_odds.main()
            saved = load_credits(path)
            text = path.read_text()
        self.assertEqual(saved.credits_remaining.tolist(), [299])
        self.assertNotIn(SECRET, text)

    def test_no_key_means_no_api_call_and_no_line(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "api_credits.csv"
            with patch.dict(os.environ, {"ODDS_API_KEY": ""}), patch.object(capture_odds, "capture") as faked, \
                    patch.object(capture_odds, "save_credits") as saver:
                self.assertEqual(capture_odds.main(), 0)
            faked.assert_not_called()
            saver.assert_not_called()
            self.assertFalse(path.exists())


class CreditsDisplayTests(unittest.TestCase):
    def test_shows_newest_check(self):
        credits = pd.DataFrame({"checked_at_utc": ["2026-12-07T09:05:00Z", "2026-12-06T18:30:00Z"],
                                "credits_remaining": [412, 430]})
        self.assertEqual(credits_status(credits),
                         ("info", "Odds API credits left this month: 412 of 500 (checked 2026-12-07 09:05 UTC)"))

    def test_under_100_warns(self):
        credits = pd.DataFrame({"checked_at_utc": ["2026-12-07T09:05:00Z"], "credits_remaining": [99]})
        level, message = credits_status(credits)
        self.assertEqual(level, "warning")
        self.assertTrue(message.startswith("Odds API credits left this month: 99 of 500 (checked 2026-12-07 09:05 UTC)"))
        self.assertIn("running low", message)
        self.assertIn("before the month resets", message)
        self.assertEqual(credits_status(credits.assign(credits_remaining=[100]))[0], "info")

    def test_no_file_says_not_checked(self):
        self.assertEqual(credits_status(None), ("info", "Credits not checked yet"))
        self.assertEqual(credits_status(pd.DataFrame(columns=["checked_at_utc", "credits_remaining"])),
                         ("info", "Credits not checked yet"))
        self.assertEqual(credits_status(pd.DataFrame({"checked_at_utc": ["2026-12-07T09:05:00Z"],
                                                      "credits_remaining": [None]})),
                         ("info", "Credits not checked yet"))

    def test_render_uses_warning_box_only_when_low(self):
        low = pd.DataFrame({"checked_at_utc": ["2026-12-07T09:05:00Z"], "credits_remaining": [12]})
        plenty = low.assign(credits_remaining=[450])
        with patch.object(weekly.st, "warning") as warning, patch.object(weekly.st, "caption") as caption:
            render_credits(low)
            render_credits(plenty)
            render_credits(None)
        self.assertEqual(warning.call_count, 1)
        self.assertEqual([c.args[0] for c in caption.call_args_list],
                         ["Odds API credits left this month: 450 of 500 (checked 2026-12-07 09:05 UTC)",
                          "Credits not checked yet"])


if __name__ == "__main__":
    unittest.main()
