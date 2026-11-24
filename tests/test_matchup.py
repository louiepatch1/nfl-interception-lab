import unittest

import pandas as pd

from matchup import evaluate_matchups, market_comparison


class MatchupTests(unittest.TestCase):
    def test_held_out_week_cannot_change_its_own_probabilities(self):
        starts = pd.DataFrame({
            "season": [2025] * 4, "week": [1, 1, 2, 2],
            "player_id": ["qb", "other", "qb", "other"],
            "opponent_team": ["BUF", "NYJ", "NYJ", "BUF"],
            "one_plus": [1, 0, 1, 0],
        })
        first = evaluate_matchups(starts, min_history=2)
        starts.loc[starts.week.eq(2), "one_plus"] = [0, 1]
        second = evaluate_matchups(starts, min_history=2)
        self.assertEqual(first.Model.tolist(), second.Model.tolist())
        self.assertEqual(first["QB starts"].tolist(), [1, 1])
        self.assertEqual(first["Defence starts"].tolist(), [1, 1])
        self.assertAlmostEqual(first.Model.iloc[0], ((11 / 21) + (20 / 41)) / 2)

    def test_market_uses_last_pregame_quote_per_book_and_removes_margin(self):
        schedule = pd.DataFrame([{"game_id": "game", "gameday": "2025-11-23", "gametime": "13:00"}])
        predictions = pd.DataFrame([
            {"game_id": "game", "player_id": "qb", "one_plus": 1, "Model": 0.55, "League": 0.5},
        ])
        common = {"game_id": "game", "player_id": "qb", "sportsbook": "Example", "under_decimal": 2.0}
        quotes = pd.DataFrame([
            dict(common, quoted_at_utc="2025-11-23T16:30:00Z", over_decimal=1.9),
            dict(common, quoted_at_utc="2025-11-23T17:30:00Z", over_decimal=1.6),
            dict(common, quoted_at_utc="2025-11-23T17:50:00", over_decimal=1.2),
            dict(common, quoted_at_utc="2025-11-23T18:00:00Z", over_decimal=1.1),
        ])
        result = market_comparison(quotes, predictions, schedule)
        self.assertEqual(len(result), 1)
        self.assertEqual(result.iloc[0].over_decimal, 1.6)
        self.assertAlmostEqual(result.iloc[0].Market, 5 / 9)
        self.assertAlmostEqual(result.iloc[0]["Market Brier"], 16 / 81)
