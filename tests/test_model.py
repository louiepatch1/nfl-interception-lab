import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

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
    def test_starter_confidence_and_estimates(self):
        starts = synthetic_starts(seasons=(2021, 2022))
        game = dict(season=2022, week=7, game_type="REG", gameday="2022-10-23", gametime="13:00",
                    away_team="AAA", home_team="BBB", spread_line=3.0, total_line=44.0,
                    away_qb_id="qb-AAA", away_qb_name="QB AAA", home_qb_id="backup", home_qb_name="Backup",
                    Status="Upcoming")
        with patch.object(weekly, "MIN_HISTORY", 8):
            table = weekly.weekly_table(pd.DataFrame([game]), starts).set_index("Team")
        self.assertEqual(table.at["AAA", "Starter confidence"], "High")
        self.assertEqual(table.at["BBB", "Starter confidence"], "Medium")
        self.assertEqual(table.at["AAA", "Expected margin"], -3.0)
        self.assertAlmostEqual(table.at["AAA", "Fair odds (decimal)"], 1 / table.at["AAA", "P(1+ INT)"])

    def test_unlisted_team_falls_back_to_last_starter(self):
        starts = synthetic_starts(seasons=(2022,))
        game = dict(season=2022, week=7, gameday="2022-10-23", gametime="13:00", away_team="CCC", home_team="DDD",
                    Status="Upcoming")
        with patch.object(weekly, "MIN_HISTORY", 8):
            table = weekly.weekly_table(pd.DataFrame([game]), starts).set_index("Team")
        self.assertEqual(table.at["CCC", "QB"], "QB CCC")
        self.assertEqual(table.at["CCC", "Starter confidence"], "Low")


if __name__ == "__main__":
    unittest.main()
