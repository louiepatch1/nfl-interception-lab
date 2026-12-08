"""Issue #20: explain the default chance of starting before injury reports come out."""

import unittest
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import pandas as pd

import weekly
from test_model import synthetic_starts

RATES = {"Out": 0.01, "Doubtful": 0.04, "Questionable": 0.57, "Not listed, missed practice": 0.44, "Not listed": 0.94}
NO_INJURIES = pd.DataFrame(columns=["season", "week", "team", "gsis_id", "report_status", "practice_status"])


class InjuryReportLabelTests(unittest.TestCase):
    def test_no_report_says_typical_rate_is_used(self):
        self.assertEqual(weekly.injury_report_label("No report yet"), "No report yet (typical rate used)")

    def test_real_statuses_are_unchanged(self):
        for status in ("Not listed", "Questionable", "Doubtful", "Out", "Not listed, missed practice", None):
            self.assertEqual(weekly.injury_report_label(status), status)


class RenderedWeeklyTableTests(unittest.TestCase):
    def render(self, injuries):
        schedule = pd.DataFrame([dict(season=2022, week=7, game_type="REG", gameday="2022-10-23", gametime="13:00",
                                      game_id="g7", away_team="CCC", home_team="DDD", spread_line=3.0,
                                      total_line=44.0, home_score=None, away_score=None)])
        fake_st = MagicMock()
        fake_st.selectbox.return_value = 7
        fake_st.toggle.return_value = False  # the full table (issue #25 added a compact view, on by default)
        with patch.object(weekly, "st", fake_st), patch.object(weekly, "MIN_HISTORY", 8):
            weekly.render_weekly(schedule, datetime(2022, 10, 20, tzinfo=timezone.utc), synthetic_starts(seasons=(2022,)),
                                 datetime(2022, 10, 20, tzinfo=timezone.utc), injuries=injuries, rates=RATES)
        weekly_call = next(c for c in fake_st.dataframe.call_args_list if "Injury report" in c.args[0])
        return weekly_call.args[0].set_index("Team"), weekly_call.kwargs["column_config"], fake_st

    def test_no_report_label_and_unchanged_chance(self):
        shown, _, _ = self.render(NO_INJURIES)
        self.assertEqual(shown.at["CCC", "Injury report"], "No report yet (typical rate used)")
        self.assertAlmostEqual(shown.at["CCC", "Chance of starting"], 94.0)  # shown in percentage points (issue #21)

    def test_real_status_shown_once_report_exists(self):
        injuries = pd.DataFrame([dict(season=2022, week=7, team="CCC", gsis_id="qb-CCC",
                                      report_status="Questionable", practice_status="Limited")])
        shown, _, _ = self.render(injuries)
        self.assertEqual(shown.at["CCC", "Injury report"], "Questionable")
        self.assertEqual(shown.at["DDD", "Injury report"], "Not listed")
        self.assertAlmostEqual(shown.at["CCC", "Chance of starting"], 57.0)

    def test_chance_of_starting_has_help_text(self):
        _, config, fake_st = self.render(NO_INJURIES)
        self.assertIs(config["Chance of starting"], fake_st.column_config.NumberColumn.return_value)
        fake_st.column_config.NumberColumn.assert_any_call(
            format="%.1f%%",
            help="Before injury reports come out, this is the typical rate for a starter who isn't on the report.")


if __name__ == "__main__":
    unittest.main()
