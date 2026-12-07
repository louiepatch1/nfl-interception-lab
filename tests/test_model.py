import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import paper
import weekly
from model import fair_decimal_odds, predict, replay, scorecard, team_game_context

CONFIG = {"kq": 400, "kd": 600, "ka": 4, "decay": 0.3, "g": 0.02, "recent": 16}


def synthetic_starts(seasons=(2020, 2021), weeks=6, teams=("AAA", "BBB", "CCC", "DDD")):
    rng = np.random.default_rng(1)
    rows = []
    for season in seasons:
        for week in range(1, weeks + 1):
            for i, team in enumerate(teams):
                opponent = teams[i ^ 1]
                attempts = int(rng.integers(20, 45))
                interceptions = int(rng.poisson(attempts * 0.022))
                rows.append(dict(season=season, week=week, team=team, opponent_team=opponent,
                                 player_id=f"qb-{team}", player_display_name=f"QB {team}",
                                 attempts=attempts, interceptions=interceptions, one_plus=int(interceptions > 0),
                                 team_margin=3.0 if i % 2 else -3.0, total_line=44.0))
    return pd.DataFrame(rows)


class ModelTests(unittest.TestCase):
    def test_target_week_outcomes_cannot_change_its_own_forecasts(self):
        starts = synthetic_starts()
        first = replay(starts, CONFIG, first_season=2020, min_history=8)
        changed = starts.copy()
        last = changed.season.eq(2021) & changed.week.eq(6)
        changed.loc[last, ["interceptions", "one_plus"]] = [[5, 1]] * last.sum()
        second = replay(changed, CONFIG, first_season=2020, min_history=8)
        keep = first.season.eq(2021) & first.week.eq(6)
        np.testing.assert_allclose(first.loc[keep, "Probability"], second.loc[keep, "Probability"])

    def test_probability_rises_with_volume_and_for_underdogs(self):
        history = synthetic_starts()
        base = dict(player_id="qb-AAA", opponent_team="BBB", total_line=44.0)
        targets = pd.DataFrame([dict(base, team_margin=7.0), dict(base, team_margin=-7.0),
                                dict(base, team_margin=0.0, total_line=54.0)])
        result = predict(history, targets, 2022, CONFIG)
        self.assertTrue(result.Probability.between(0, 1).all())
        self.assertGreater(result.Probability.iloc[1], result.Probability.iloc[0])
        self.assertGreater(result["Expected attempts"].iloc[2], 10)

    def test_unknown_qb_gets_league_rate(self):
        history = synthetic_starts()
        target = pd.DataFrame([dict(player_id="new", opponent_team="BBB", team_margin=0.0, total_line=44.0)])
        result = predict(history, target, 2022, {**CONFIG, "decay": 0.0})
        league = history.interceptions.sum() / history.attempts.sum()
        self.assertAlmostEqual(result["QB INT per attempt"].iloc[0], league)

    def why_targets(self):
        base = dict(opponent_team="BBB", total_line=44.0)
        return pd.DataFrame([dict(base, player_id="qb-AAA", team_margin=7.0),
                             dict(base, player_id="qb-CCC", team_margin=-7.0),
                             dict(base, player_id="qb-DDD", team_margin=0.0, total_line=54.0),
                             dict(base, player_id="new", team_margin=np.nan)])

    def test_probabilities_unchanged_by_breakdown_columns(self):
        # Reference values produced by model.predict before the "Why this number?" columns were added (issue #24).
        result = predict(synthetic_starts(), self.why_targets(), 2022, CONFIG)
        np.testing.assert_allclose(result.Probability,
                                   [0.6300816702276663, 0.668536188583928, 0.5697621645369202, 0.6027954142751061],
                                   rtol=0, atol=1e-15)

    def test_breakdown_pieces_multiply_back_to_expected_interceptions(self):
        history = synthetic_starts()
        result = predict(history, self.why_targets(), 2022, CONFIG)
        product = (result["QB INT per attempt"] * result["Defence factor"] * result["Expected attempts"]
                   * result["Game-script factor"])
        np.testing.assert_allclose(product, result["Expected INTs"], rtol=1e-12)
        np.testing.assert_allclose(1 - np.exp(-result["Expected INTs"]), result.Probability, rtol=1e-12)
        shrunk = ((result["QB weighted INTs"] + result["Shrinkage attempts"] * result["League INT per attempt"])
                  / (result["QB weighted attempts"] + result["Shrinkage attempts"]))
        np.testing.assert_allclose(shrunk, result["QB INT per attempt"], rtol=1e-12)
        aaa = history.player_id.eq("qb-AAA")
        self.assertEqual(result["QB INTs in history"].iloc[0], history.interceptions[aaa].sum())
        self.assertEqual(result["QB attempts in history"].iloc[0], history.attempts[aaa].sum())
        self.assertTrue(np.isnan(result["QB raw INT per attempt"].iloc[3]))
        self.assertEqual(result["QB attempts in history"].iloc[3], 0)

    def test_fair_odds_are_reciprocal_probability(self):
        np.testing.assert_allclose(fair_decimal_odds([0.5, 0.25]), [2.0, 4.0])

    def test_game_context_signs_spread_by_side(self):
        schedule = pd.DataFrame([dict(season=2025, week=1, game_type="REG", home_team="BUF", away_team="NYJ",
                                      spread_line=6.5, total_line=44.5)])
        context = team_game_context(schedule).set_index("team")
        self.assertEqual(context.at["BUF", "team_margin"], 6.5)
        self.assertEqual(context.at["NYJ", "team_margin"], -6.5)

    def test_scorecard_interval_brackets_point_estimate(self):
        scored = replay(synthetic_starts(), CONFIG, first_season=2020, min_history=8)
        card = scorecard(scored.assign(Period="Tuning"), ["Probability"])
        row = card.loc[card.Period.eq("Tuning") & card.Forecast.eq("Probability")].iloc[0]
        self.assertLessEqual(row["95% interval low"], row["Log loss vs 50%"])
        self.assertGreaterEqual(row["95% interval high"], row["Log loss vs 50%"])


class WeeklyTableTests(unittest.TestCase):
    rates = {"Out": 0.01, "Doubtful": 0.04, "Questionable": 0.57, "Not listed, missed practice": 0.44, "Not listed": 0.94}

    def game(self, **extra):
        return dict(dict(season=2022, week=7, game_type="REG", gameday="2022-10-23", gametime="13:00",
                         game_id="g7", away_team="AAA", home_team="BBB", spread_line=3.0, total_line=44.0,
                         Status="Upcoming"), **extra)

    def table(self, game, starts, injuries=None, depth=None, market=None):
        with patch.object(weekly, "MIN_HISTORY", 8):
            return weekly.weekly_table(pd.DataFrame([game]), starts, injuries, depth, self.rates, market).set_index("Team")

    def test_listed_incumbent_gets_injury_based_chance_and_estimates(self):
        starts = synthetic_starts(seasons=(2021, 2022))
        injuries = pd.DataFrame([dict(season=2022, week=7, team="AAA", gsis_id="qb-AAA",
                                      report_status="Questionable", practice_status="Limited")])
        game = self.game(away_qb_id="qb-AAA", away_qb_name="QB AAA", home_qb_id="backup", home_qb_name="Backup")
        table = self.table(game, starts, injuries)
        self.assertEqual(table.at["AAA", "Injury report"], "Questionable")
        self.assertAlmostEqual(table.at["AAA", "Chance of starting"], 0.57)
        self.assertEqual(table.at["BBB", "Injury report"], "Not listed")
        self.assertTrue(pd.isna(table.at["BBB", "Chance of starting"]))
        self.assertEqual(table.at["AAA", "Expected margin"], -3.0)
        self.assertAlmostEqual(table.at["AAA", "Fair odds (decimal)"], 1 / table.at["AAA", "P(1+ INT)"])

    def test_no_report_yet_uses_not_listed_rate(self):
        starts = synthetic_starts(seasons=(2022,))
        table = self.table(self.game(away_team="CCC", home_team="DDD"), starts, injuries=pd.DataFrame(
            columns=["season", "week", "team", "gsis_id", "report_status", "practice_status"]))
        self.assertEqual(table.at["CCC", "QB"], "QB CCC")
        self.assertEqual(table.at["CCC", "Injury report"], "No report yet")
        self.assertAlmostEqual(table.at["CCC", "Chance of starting"], 0.94)

    def test_ruled_out_incumbent_is_replaced_from_depth_chart(self):
        starts = synthetic_starts(seasons=(2022,))
        injuries = pd.DataFrame([dict(season=2022, week=7, team="CCC", gsis_id="qb-CCC", report_status="Out",
                                      practice_status="Did Not Participate In Practice")])
        depth = pd.DataFrame([dict(team="CCC", gsis_id="qb-CCC", player_name="QB CCC", pos_rank=1),
                              dict(team="CCC", gsis_id="backup-CCC", player_name="Backup CCC", pos_rank=2)])
        table = self.table(self.game(away_team="CCC", home_team="DDD"), starts, injuries, depth)
        self.assertEqual(table.at["CCC", "QB"], "Backup CCC")
        self.assertAlmostEqual(table.at["CCC", "Chance of starting"], 0.99)
        self.assertIn("QB CCC is Out", table.at["CCC", "Starter evidence"])

    def test_market_columns_join_on_game_and_player(self):
        starts = synthetic_starts(seasons=(2022,))
        market = pd.DataFrame([dict(game_id="g7", player_id="qb-CCC", Books=2, **{
            "Market P(1+ INT)": 0.45, "Best over price": 5.0, "Best under price": 1.7})])
        table = self.table(self.game(away_team="CCC", home_team="DDD"), starts, market=market)
        self.assertAlmostEqual(table.at["CCC", "Market P(1+ INT)"], 0.45)
        self.assertTrue(pd.isna(table.at["DDD", "Market P(1+ INT)"]))
        self.assertAlmostEqual(table.at["CCC", "Market fair odds"], 1 / 0.45)
        self.assertEqual(table.at["CCC", "Value check"], "Value: over 0.5 at 5.00")
        self.assertIsNone(table.at["DDD", "Value check"])

    def test_why_this_number_rebuilds_the_table_probability(self):
        starts = synthetic_starts(seasons=(2021, 2022))
        game = self.game(away_qb_id="qb-AAA", away_qb_name="QB AAA", home_qb_id="qb-BBB", home_qb_name="QB BBB")
        table = self.table(game, starts)
        row = table.loc["AAA"].copy()
        steps = weekly.why_this_number(row)
        self.assertEqual(len(steps), 6)
        self.assertIn("underdog", steps[3])
        rate, defence, attempts, script = (row["why: QB INT per attempt"], row["why: Defence factor"],
                                           row["why: Expected attempts"], row["why: Game-script factor"])
        # Multiplying the pieces as shown (to display rounding) gives the probability in the table.
        shown = round(100 * rate, 3) / 100 * round(defence, 3) * round(attempts, 1) * round(script, 3)
        self.assertAlmostEqual(1 - np.exp(-shown), row["P(1+ INT)"], places=3)
        self.assertIn(f"{row['P(1+ INT)']:.1%}", steps[5])

    def test_why_this_number_without_estimate_gives_no_steps(self):
        starts = synthetic_starts(seasons=(2022,))
        with patch.object(weekly, "MIN_HISTORY", 10_000):
            table = weekly.weekly_table(pd.DataFrame([self.game()]), starts, rates=self.rates)
        self.assertIsNone(weekly.why_this_number(table.iloc[0]))
        unknown = table.iloc[0].copy()
        unknown["P(1+ INT)"] = float("nan")
        self.assertIsNone(weekly.why_this_number(unknown))

    def test_rows_without_odds_say_odds_due_and_no_market_cell_says_none(self):
        starts = synthetic_starts(seasons=(2022,))
        market = pd.DataFrame([dict(game_id="g7", player_id="qb-CCC", Books=2, **{
            "Market P(1+ INT)": 0.45, "Best over price": 5.0, "Best under price": 1.7})])
        table = self.table(self.game(away_team="CCC", home_team="DDD"), starts, market=market)
        shown = weekly.market_display(weekly.value_first(table.reset_index())).set_index("Team")
        self.assertEqual(list(shown.index), ["CCC", "DDD"])
        self.assertEqual(shown.at["DDD", "Value check"], "Odds due Thursday")
        market_columns = ["Value check", *weekly.MARKET_NUMBER_FORMATS]
        for column in market_columns:
            for value in shown[column]:
                self.assertFalse(value is None or pd.isna(value) or "None" in str(value), (column, value))
        for column in weekly.MARKET_NUMBER_FORMATS:
            self.assertEqual(shown.at["DDD", column], "–")
        self.assertEqual(shown.at["CCC", "Value check"], "Value: over 0.5 at 5.00")
        self.assertEqual(shown.at["CCC", "Market P(1+ INT)"], "45%")
        self.assertEqual(shown.at["CCC", "Market fair odds"], "2.22")
        self.assertEqual(shown.at["CCC", "Best over price"], "5.00")
        self.assertEqual(shown.at["CCC", "Best under price"], "1.70")
        self.assertEqual(shown.at["CCC", "Books"], "2")
        edge = table.at["CCC", "Model expected return"]
        self.assertEqual(shown.at["CCC", "Model expected return"], f"{edge * 100:,.2f}".rstrip("0").rstrip(".") + "%")
        self.assertTrue(pd.isna(table.at["DDD", "Market P(1+ INT)"]))  # the underlying table is unchanged

    def test_value_rows_still_sort_first_with_mixed_odds(self):
        table = pd.DataFrame({"QB": ["No odds", "No value", "Value"],
                              "Value check": [None, "No value", "Value: over 0.5 at 3.00"],
                              "Model expected return": [None, -0.02, 0.12],
                              "Market P(1+ INT)": [float("nan"), 0.4, 0.4], "Best over price": [float("nan"), 2.4, 3.0],
                              "Best under price": [float("nan"), 1.6, 1.5], "Books": [float("nan"), 3, 3]})
        shown = weekly.market_display(weekly.value_first(table))
        self.assertEqual(list(shown.QB), ["Value", "No value", "No odds"])
        self.assertEqual(list(shown["Value check"]), ["Value: over 0.5 at 3.00", "No value", "Odds due Thursday"])
        self.assertEqual(list(shown["Model expected return"]), ["12%", "-2%", "–"])

    def test_priced_row_without_model_estimate_shows_dash_not_none(self):
        table = pd.DataFrame({"Value check": [None], "Model expected return": [None], "Market P(1+ INT)": [0.4],
                              "Best over price": [2.4], "Best under price": [1.6], "Books": [1.0]})
        shown = weekly.market_display(table)
        self.assertEqual(shown.at[0, "Value check"], "–")
        self.assertEqual(shown.at[0, "Books"], "1")

    def test_display_leaves_table_without_market_alone(self):
        table = pd.DataFrame({"QB": ["A"], "P(1+ INT)": [0.5]})
        pd.testing.assert_frame_equal(weekly.market_display(weekly.value_first(table)), table)


if __name__ == "__main__":
    unittest.main()


class ValueCheckTests(unittest.TestCase):
    def test_value_requires_threshold_and_picks_better_side(self):
        self.assertEqual(paper.value_check(0.55, 2.0, 1.8)[0], "Value: over 0.5 at 2.00")
        label, edge = paper.value_check(0.52, 2.0, 1.8)
        self.assertEqual(label, "No value")
        self.assertAlmostEqual(edge, 0.04)
        self.assertEqual(paper.value_check(0.40, 1.9, 1.95)[0], "Value: under 0.5 at 1.95")
        self.assertEqual(paper.value_check(0.5, float("nan"), float("nan")), (None, None))
