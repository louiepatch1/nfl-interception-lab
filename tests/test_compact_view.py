import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd

import weekly
from test_model import synthetic_starts

WEEKLY = Path(__file__).resolve().parents[1] / "weekly.py"


def sample_table():
    """A This week table after the value-first sort and market_display, with one row of each kind."""
    table = pd.DataFrame({
        "QB": ["Under QB", "Over QB", "No value QB", "No odds QB"],
        "Team": ["AAA", "BBB", "CCC", "DDD"],
        "P(1+ INT)": [0.30, 0.60, 0.45, 0.50],
        "Fair odds (decimal)": [1 / 0.30, 1 / 0.60, 1 / 0.45, 2.0],
        "Value check": ["Value: under 0.5 at 1.60", "Value: over 0.5 at 2.10", "No value", None],
        "Model expected return": [0.12, 0.26, -0.03, None],
        "Market P(1+ INT)": [0.40, 0.45, 0.45, float("nan")],
        "Best over price": [2.40, 2.10, 2.05, float("nan")],
        "Best under price": [1.60, 1.70, 1.75, float("nan")],
        "Books": [3, 3, 2, float("nan")],
    })
    return weekly.market_display(weekly.value_first(table))


class CompactViewTests(unittest.TestCase):
    def test_compact_view_shows_only_four_columns(self):
        compact = weekly.compact_table(sample_table())
        self.assertEqual(list(compact.columns), ["Value check", "QB", "Model odds", "Best price"])

    def test_model_odds_is_the_fair_odds_column(self):
        full = sample_table()
        compact = weekly.compact_table(full)
        self.assertEqual(list(compact["Model odds"]), list(full["Fair odds (decimal)"]))

    def test_best_price_follows_the_flagged_side(self):
        compact = weekly.compact_table(sample_table()).set_index("QB")
        self.assertEqual(compact.at["Under QB", "Best price"], "1.60")   # under flag: under price
        self.assertEqual(compact.at["Over QB", "Best price"], "2.10")    # over flag: over price
        self.assertEqual(compact.at["No value QB", "Best price"], "2.05")  # no flag: over price
        self.assertEqual(compact.at["No odds QB", "Best price"], "–")    # no odds: dash, not None
        self.assertEqual(compact.at["No odds QB", "Value check"], "Odds due Thursday")

    def test_best_price_helper(self):
        self.assertEqual(weekly.best_price("Value: under 0.5 at 1.60", 2.4, 1.6), 1.6)
        self.assertEqual(weekly.best_price("Value: over 0.5 at 2.40", 2.4, 1.6), 2.4)
        self.assertEqual(weekly.best_price("No value", 2.4, 1.6), 2.4)
        self.assertEqual(weekly.best_price(None, 2.4, 1.6), 2.4)

    def test_sort_order_is_the_same_in_both_views(self):
        full = sample_table()
        compact = weekly.compact_table(full)
        self.assertEqual(list(compact.QB), list(full.QB))
        self.assertEqual(list(compact.QB), ["Over QB", "Under QB", "No value QB", "No odds QB"])

    def test_full_table_is_not_changed(self):
        full = sample_table()
        before = full.copy()
        weekly.compact_table(full)
        pd.testing.assert_frame_equal(full, before)

    def test_table_without_odds_still_has_compact_columns(self):
        table = pd.DataFrame({"QB": ["A"], "Fair odds (decimal)": [2.5]})
        compact = weekly.compact_table(table)
        self.assertEqual(list(compact.columns), weekly.COMPACT_COLUMNS)
        self.assertEqual(compact.at[0, "Best price"], "–")

    def test_toggle_is_on_by_default_above_the_table(self):
        source = WEEKLY.read_text(encoding="utf-8")
        self.assertIn('st.toggle("Compact view", value=True', source)
        body = source[source.index("def render_weekly("):source.index("def render_full_table(")]
        self.assertLess(body.index('st.toggle("Compact view"'), body.index("st.dataframe(compact_table(table)"))
        self.assertIn("render_full_table(table, shown)", body)



class RenderedCompactViewTests(unittest.TestCase):
    def render(self, compact):
        schedule = pd.DataFrame([dict(season=2022, week=7, game_type="REG", gameday="2022-10-23", gametime="13:00",
                                      game_id="g7", away_team="CCC", home_team="DDD", spread_line=3.0,
                                      total_line=44.0, home_score=None, away_score=None)])
        fake_st = MagicMock()
        fake_st.selectbox.return_value = 7
        fake_st.toggle.return_value = compact
        with patch.object(weekly, "st", fake_st), patch.object(weekly, "MIN_HISTORY", 8):
            weekly.render_weekly(schedule, datetime(2022, 10, 20, tzinfo=timezone.utc), synthetic_starts(seasons=(2022,)),
                                 datetime(2022, 10, 20, tzinfo=timezone.utc))
        return fake_st

    def test_toggle_on_by_default_and_shows_compact_table(self):
        fake_st = self.render(True)
        self.assertEqual(fake_st.toggle.call_args.args[0], "Compact view")
        self.assertIs(fake_st.toggle.call_args.kwargs["value"], True)
        self.assertEqual(fake_st.dataframe.call_count, 1)
        self.assertEqual(list(fake_st.dataframe.call_args.args[0].columns), weekly.COMPACT_COLUMNS)

    def test_toggle_off_shows_full_table(self):
        fake_st = self.render(False)
        self.assertEqual(fake_st.dataframe.call_count, 1)
        columns = list(fake_st.dataframe.call_args.args[0].columns)
        self.assertIn("Fair odds (decimal)", columns)
        self.assertIn("P(1+ INT)", columns)
        self.assertNotIn("Model odds", columns)

    def test_why_this_number_shows_in_both_views(self):
        for compact in (True, False):
            with self.subTest(compact=compact):
                fake_st = self.render(compact)
                labels = [c.args[0] for c in fake_st.selectbox.call_args_list]
                self.assertIn("Explain a QB's number", labels)
                fake_st.expander.assert_any_call("Why this number?")


if __name__ == "__main__":
    unittest.main()
