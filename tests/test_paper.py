import unittest

import pandas as pd

from paper import forecast_scores, latest_forecasts, paper_bets, paper_summary, settle, value_check

KICKOFFS = pd.DataFrame([dict(game_id="g1", kickoff=pd.Timestamp("2026-12-13 13:00", tz="America/New_York")),
                         dict(game_id="g2", kickoff=pd.Timestamp("2026-12-20 13:00", tz="America/New_York"))])


def ledger_row(**extra):
    base = dict(frozen_at_utc="2026-12-10T19:00:00Z", season=2026, week=14, game_id="g1", Kickoff="2026-12-13 13:00",
                Team="AAA", player_id="qa", QB="QB A", **{"P(1+ INT)": 0.6})
    return dict(base, **extra)


class PaperTests(unittest.TestCase):
    def test_latest_pre_kickoff_forecast_wins(self):
        ledger = pd.DataFrame([ledger_row(), ledger_row(frozen_at_utc="2026-12-13T15:30:00Z", **{"P(1+ INT)": 0.55}),
                               ledger_row(frozen_at_utc="2026-12-13T19:00:00Z", **{"P(1+ INT)": 0.1})])
        latest = latest_forecasts(ledger, KICKOFFS)
        self.assertEqual(len(latest), 1)
        self.assertAlmostEqual(latest["P(1+ INT)"].iloc[0], 0.55)

    def test_settlement_win_loss_void_pending(self):
        forecasts = pd.DataFrame([ledger_row(), ledger_row(Team="BBB", player_id="qb"), ledger_row(Team="CCC", player_id="qc"),
                                  ledger_row(Team="DDD", player_id="qd", week=15, game_id="g2")])
        appearances = pd.DataFrame([dict(season=2026, week=14, team="AAA", player_id="qa", interceptions=2),
                                    dict(season=2026, week=14, team="BBB", player_id="qb", interceptions=0),
                                    dict(season=2026, week=14, team="CCC", player_id="backup", interceptions=1)])
        results = settle(forecasts, appearances).set_index("Team").Result
        self.assertEqual(results.to_dict(), {"AAA": "1+ INT", "BBB": "No INT", "CCC": "Void (did not play)", "DDD": "Pending"})

    def test_paper_bets_and_summary(self):
        settled = pd.DataFrame([
            dict(ledger_row(), Result="1+ INT", one_plus=1.0),                                  # over value, wins at 2.0
            dict(ledger_row(Team="BBB", player_id="qb", QB="QB B", **{"P(1+ INT)": 0.3}), Result="1+ INT", one_plus=1.0),  # under value, loses
            dict(ledger_row(Team="CCC", player_id="qc", QB="QB C"), Result="Void (did not play)", one_plus=float("nan")),
        ])
        market = pd.DataFrame([dict(game_id="g1", player_id="qa", **{"Best over price": 2.0, "Best under price": 1.8}),
                               dict(game_id="g1", player_id="qb", **{"Best over price": 2.6, "Best under price": 1.6}),
                               dict(game_id="g1", player_id="qc", **{"Best over price": 2.0, "Best under price": 1.8})])
        bets = paper_bets(settled, market).set_index("QB")
        self.assertEqual((bets.loc["QB A", "Bet"], bets.loc["QB A", "Profit"]), ("Over 0.5", 1.0))
        self.assertEqual((bets.loc["QB B", "Bet"], bets.loc["QB B", "Profit"]), ("Under 0.5", -1.0))
        self.assertEqual((bets.loc["QB C", "Stake"], bets.loc["QB C", "Profit"]), (0.0, 0.0))
        summary = paper_summary(paper_bets(settled, market))
        self.assertEqual(summary["Bets settled"], 2)
        self.assertEqual(summary["Voids"], 1)
        self.assertAlmostEqual(summary["Profit (£)"], 0.0)
        self.assertAlmostEqual(summary["Largest drawdown (£)"], 1.0)

    def test_forecast_scores_compare_market_on_same_games(self):
        settled = pd.DataFrame([dict(ledger_row(), Result="1+ INT", one_plus=1.0),
                                dict(ledger_row(player_id="qx"), Result="No INT", one_plus=0.0)])
        market = pd.DataFrame([dict(game_id="g1", player_id="qa", **{"Market P(1+ INT)": 0.5})])
        scores = forecast_scores(settled, market).set_index(["Sample", "Forecast"])
        self.assertEqual(scores.loc[("All settled", "Model"), "QB-games"], 2)
        self.assertEqual(scores.loc[("With market price", "Market (no-vig)"), "QB-games"], 1)
        self.assertAlmostEqual(scores.loc[("With market price", "Model"), "Brier"], 0.16)

    def test_value_check_threshold(self):
        self.assertEqual(value_check(0.53, 2.0, 1.8)[0], "Value: over 0.5 at 2.00")
        self.assertEqual(value_check(0.52, 2.0, 1.8)[0], "No value")


if __name__ == "__main__":
    unittest.main()
