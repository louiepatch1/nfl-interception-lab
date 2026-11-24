import unittest

import pandas as pd

from data import fixture_status, prepare_player_stats, reconcile_appearances, starter_coverage
from research import baseline_calibration, chronological_baseline, paired_baseline_scores


class PlayerStatsTests(unittest.TestCase):
    def setUp(self):
        self.row = dict(
            week=1, season_type="REG", position="QB", recent_team="BUF",
            player_id="qb", player_name="QB", attempts=30, passing_interceptions=1,
        )

    def test_aliases_and_identical_duplicates(self):
        stats = prepare_player_stats(pd.DataFrame([self.row, self.row]), 2025)
        self.assertEqual(len(stats), 1)
        self.assertEqual(stats.iloc[0].team, "BUF")
        self.assertEqual(stats.iloc[0].interceptions, 1)

    def test_missing_interceptions_are_rejected(self):
        row = dict(self.row, passing_interceptions=None)
        with self.assertRaisesRegex(ValueError, "interceptions"):
            prepare_player_stats(pd.DataFrame([row]), 2025)

    def test_conflicting_duplicate_is_rejected(self):
        rows = [self.row, dict(self.row, passing_interceptions=2)]
        with self.assertRaisesRegex(ValueError, "appearance key"):
            prepare_player_stats(pd.DataFrame(rows), 2025)


class ReconciliationTests(unittest.TestCase):
    def test_only_completed_regular_schedule_games_qualify(self):
        common = dict(
            season=2025, game_type="REG", home_team="BUF", away_team="NYJ",
            home_qb_id="starter", away_qb_id="away", home_score=20, away_score=10,
        )
        schedule = pd.DataFrame([
            dict(common, week=1), dict(common, week=1, game_type="POST"),
            dict(common, week=2), dict(common, week=3),
            dict(common, week=4, home_score=None, away_score=None),
            dict(common, week=5, home_qb_id=None),
        ])
        appearances = pd.DataFrame([
            dict(season=2025, week=week, team="BUF", player_id=qb,
                 player_display_name=qb, interceptions=0)
            for week, qb in [(1, "starter"), (2, "backup"), (3, "two"),
                             (3, "three"), (4, "starter"), (5, "backup")]
        ])
        result = reconcile_appearances(appearances, schedule)
        self.assertEqual(result["Reconciled status"].tolist(),
                         ["Starter", "Inferred starter", "Unresolved", "Unresolved", "Unknown", "Unknown"])
        coverage, issues = starter_coverage(result, schedule, [2025])
        self.assertEqual(coverage.iloc[0].tolist(), [2025, 8, 1, 7])
        self.assertEqual(issues["Qualifying QBs"].value_counts().to_dict(), {0: 4, 1: 2, 2: 1})

    def test_ambiguous_schedule_keys_are_excluded_from_matches(self):
        schedule = pd.DataFrame([
            dict(season=2025, week=1, game_type="REG", home_team="BUF", away_team=team,
                 home_qb_id="qb", away_qb_id="away", home_score=20, away_score=10)
            for team in ["NYJ", "NE"]
        ])
        players = pd.DataFrame([dict(season=2025, week=1, team="BUF", player_id="qb",
                                     player_display_name="QB", interceptions=0)])
        result = reconcile_appearances(players, schedule)
        self.assertEqual(result.iloc[0]["Starter status"], "Unknown")
        _, issues = starter_coverage(result, schedule, [2025])
        self.assertEqual(issues.Diagnostic.eq("Ambiguous schedule team-week").sum(), 2)


class BaselineTests(unittest.TestCase):
    def test_same_week_and_future_outcomes_are_held_out(self):
        data = pd.DataFrame([
            (2025, 1, 0), (2025, 1, 1), (2025, 2, 1), (2025, 2, 1), (2026, 1, 0),
        ], columns=["season", "week", "one_plus"])
        weeks = chronological_baseline(data.iloc[::-1], min_history=2)
        self.assertEqual(weeks["Baseline"].tolist(), [0.5, 0.75])
        self.assertEqual(weeks["Prior observations"].tolist(), [2, 4])
        self.assertAlmostEqual(weeks["Squared error total"].sum() / weeks["count"].sum(), 17 / 48)

    def test_calibration_weights_by_appearances_and_retains_zero_and_one(self):
        weeks = pd.DataFrame({
            "Baseline": [0.0, 0.05, 1.0], "count": [1, 9, 2], "sum": [0, 2, 2],
        })
        table = baseline_calibration(weeks)
        self.assertEqual(table["Held-out appearances"].tolist(), [10, 2])
        self.assertAlmostEqual(table.loc[0, "Mean forecast"], 0.045)
        self.assertEqual(table["Observed frequency"].tolist(), [0.2, 1.0])

class FixtureTests(unittest.TestCase):
    def test_eastern_kickoff_and_final_score_are_distinct(self):
        schedule = pd.DataFrame({
            "gameday": ["2026-11-23"] * 4,
            "gametime": ["20:15", "20:30", "20:45", None],
            "home_score": [None, None, 21, None],
            "away_score": [None, None, 10, None],
        })
        status = fixture_status(schedule, pd.Timestamp("2026-11-24T01:20:00Z"))
        self.assertEqual(status.tolist(), [
            "Final score pending", "Upcoming", "Completed", "Kickoff time unavailable",
        ])

class PairedBaselineTests(unittest.TestCase):
    def test_shared_targets_and_earlier_training_rows(self):
        data = pd.DataFrame([
            (2025, 2, 0, "Starter", "Starter"),
            (2025, 1, 1, "Non-starter", "Inferred starter"),
            (2025, 1, 0, "Starter", "Starter"),
            (2025, 2, 1, "Non-starter", "Non-starter"),
            (2025, 1, 1, "Non-starter", "Non-starter"),
        ], columns=["season", "week", "one_plus", "Starter status", "Reconciled status"])
        scores = paired_baseline_scores(data, min_history=1)
        overall = scores[scores["Evaluation season"].eq("All selected")].set_index("Training cohort")
        self.assertTrue(overall["Held-out appearances"].eq(1).all())
        self.assertAlmostEqual(overall.loc["All appearances", "Brier"], 4 / 9)
        self.assertAlmostEqual(overall.loc["Schedule-matched", "Brier"], 0)
        self.assertAlmostEqual(overall.loc["Schedule-matched + inferred", "Brier"], 0.25)
        self.assertTrue(paired_baseline_scores(data, min_history=2).empty)
