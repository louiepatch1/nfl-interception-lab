import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import streamlit as st
from streamlit.testing.v1 import AppTest

from odds import kickoff_times
from test_model import synthetic_starts
from weekly import uk_kickoff, weekly_table


class UkKickoffTests(unittest.TestCase):
    def test_winter_game_is_five_hours_ahead(self):
        self.assertEqual(uk_kickoff("2026-12-14", "13:00"), "Mon 14 Dec 18:00")

    def test_september_game_is_five_hours_ahead(self):
        self.assertEqual(uk_kickoff("2026-09-13", "13:00"), "Sun 13 Sep 18:00")

    def test_week_after_uk_clocks_go_back_is_four_hours_ahead(self):
        # UK clocks go back on 25 October 2026; US clocks not until 1 November 2026.
        self.assertEqual(uk_kickoff("2026-10-25", "13:00"), "Sun 25 Oct 17:00")
        self.assertEqual(uk_kickoff("2026-10-29", "20:15"), "Fri 30 Oct 00:15")

    def test_missing_kickoff_time_shows_date_only(self):
        self.assertEqual(uk_kickoff("2026-12-14", None), "Mon 14 Dec")
        self.assertEqual(uk_kickoff("2026-12-14", float("nan")), "Mon 14 Dec")
        self.assertEqual(uk_kickoff("2026-12-14", ""), "Mon 14 Dec")
        self.assertEqual(uk_kickoff(None, None), "")
        self.assertEqual(uk_kickoff(float("nan"), "13:00"), "")

    def test_weekly_table_kickoff_column_is_uk_time(self):
        game = dict(season=2022, week=7, game_type="REG", gameday="2022-10-23", gametime="13:00", game_id="g7",
                    away_team="AAA", home_team="BBB", spread_line=3.0, total_line=44.0, Status="Upcoming")
        rates = {"Out": 0.01, "Doubtful": 0.04, "Questionable": 0.57, "Not listed, missed practice": 0.44, "Not listed": 0.94}
        starts = synthetic_starts(seasons=(2021, 2022))
        table = weekly_table(pd.DataFrame([game]), starts, rates=rates)
        self.assertEqual(set(table.Kickoff), {"Sun 23 Oct 18:00"})
        missing = weekly_table(pd.DataFrame([dict(game, gametime=None)]), starts, rates=rates)
        self.assertEqual(set(missing.Kickoff), {"Sun 23 Oct"})

    def test_odds_cut_off_still_uses_us_eastern_kickoff(self):
        schedule = pd.DataFrame([dict(game_id="g1", gameday="2026-12-13", gametime="13:00")])
        kickoff = kickoff_times(schedule).kickoff.iloc[0]
        self.assertEqual(str(kickoff.tz), "America/New_York")
        self.assertEqual(kickoff.tz_convert("UTC"), pd.Timestamp("2026-12-13 18:00", tz="UTC"))

    def test_fixture_archive_shows_uk_kickoff(self):
        year = datetime.now(timezone.utc).year
        schedule = pd.DataFrame([
            dict(season=year, week=1, game_type="REG", home_team="BUF", away_team="NYJ", gameday=f"{year}-12-14",
                 gametime="13:00", home_qb_id="a", away_qb_id="b", home_score=None, away_score=None),
            dict(season=year, week=1, game_type="REG", home_team="KC", away_team="DEN", gameday=f"{year}-12-14",
                 gametime=None, home_qb_id="c", away_qb_id="d", home_score=None, away_score=None),
        ])
        st.cache_data.clear()  # other app tests in this process cache their own schedule
        with patch("pandas.read_parquet", side_effect=OSError("Offline player feed")), patch(
            "pandas.read_csv", return_value=schedule,
        ):
            app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py").run()
            self.assertFalse(list(app.exception))
            archive = app.tabs[4]
            shown = archive.dataframe[0].value
            self.assertNotIn("gametime", shown)
            first = pd.Timestamp(f"{year}-12-14 13:00", tz="America/New_York").tz_convert("Europe/London")
            self.assertEqual(shown.Kickoff.iloc[0], f"{first:%a} {first.day} {first:%b %H:%M}")
            self.assertEqual(shown.Kickoff.iloc[1], f"{first:%a} {first.day} {first:%b}")
            self.assertTrue(any("Kickoff times are UK time" in c.value for c in archive.caption))


if __name__ == "__main__":
    unittest.main()
