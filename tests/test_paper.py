import unittest

import pandas as pd

from paper import (blend_weight, first_forecasts, forecast_scores, latest_forecasts, movement_summary, paper_bets,
                   paper_summary, price_movement, settle, value_check)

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

    def test_first_forecast_is_earliest_before_kickoff(self):
        ledger = pd.DataFrame([ledger_row(frozen_at_utc="2026-12-13T15:30:00Z", **{"P(1+ INT)": 0.55}), ledger_row()])
        self.assertAlmostEqual(first_forecasts(ledger, KICKOFFS)["P(1+ INT)"].iloc[0], 0.6)

    def test_price_movement_and_closing_line_value(self):
        # Kickoff 2026-12-13 18:00 UTC. Opening: 2.10/1.75 at freeze; closing: 1.80/2.00 at 17:30 UTC.
        def quote(captured, over, under, book="a"):
            return dict(game_id="g1", player_id="qa", sportsbook=book, point=0.5, captured_at_utc=captured,
                        over_decimal=over, under_decimal=under)
        odds = pd.DataFrame([quote("2026-12-10T19:05:00Z", 2.10, 1.75), quote("2026-12-13T17:30:00Z", 1.80, 2.00),
                             quote("2026-12-13T18:30:00Z", 3.0, 1.3)])  # after kickoff: ignored
        forecasts = first_forecasts(pd.DataFrame([ledger_row()]), KICKOFFS)
        moves = price_movement(forecasts, odds, KICKOFFS)
        self.assertEqual(len(moves), 1)
        row = moves.iloc[0]
        opening, closing = (1 / 2.10) / (1 / 2.10 + 1 / 1.75), (1 / 1.80) / (1 / 1.80 + 1 / 2.00)
        self.assertAlmostEqual(row["Opening market P"], opening)
        self.assertAlmostEqual(row["Move towards model"], closing - opening)  # model 0.6 above market; market rose
        self.assertEqual(row["Value flag"], "Over 0.5")  # 0.6 × 2.10 − 1 = +26%
        self.assertAlmostEqual(row["Closing line value"], 2.10 * closing - 1)
        summary = movement_summary(moves)
        self.assertEqual(summary["Share moved towards model"], 1.0)

    def test_price_movement_needs_a_later_closing_snapshot(self):
        odds = pd.DataFrame([dict(game_id="g1", player_id="qa", sportsbook="a", point=0.5,
                                  captured_at_utc="2026-12-10T19:05:00Z", over_decimal=2.1, under_decimal=1.75)])
        forecasts = first_forecasts(pd.DataFrame([ledger_row()]), KICKOFFS)
        self.assertTrue(price_movement(forecasts, odds, KICKOFFS).empty)
        self.assertEqual(movement_summary(price_movement(forecasts, odds, KICKOFFS)), {})

    def test_blend_weight_prefers_the_better_forecast(self):
        import numpy as np
        rng = np.random.default_rng(1)
        truth = rng.uniform(0.3, 0.7, 400)
        y = (rng.uniform(size=400) < truth).astype(float)
        settled = pd.DataFrame({"season": 2026, "week": np.arange(400) // 20, "game_id": [f"g{i}" for i in range(400)],
                                "player_id": "q", "P(1+ INT)": truth, "Result": np.where(y == 1, "1+ INT", "No INT"),
                                "one_plus": y})
        market = settled[["game_id", "player_id"]].assign(**{"Market P(1+ INT)": 0.5})
        self.assertGreaterEqual(blend_weight(settled, market)["Best model weight"], 0.7)
        noisy = settled.assign(**{"P(1+ INT)": rng.uniform(0.2, 0.8, 400)})
        market_good = settled[["game_id", "player_id"]].assign(**{"Market P(1+ INT)": truth})
        self.assertLessEqual(blend_weight(noisy, market_good)["Best model weight"], 0.2)

    def test_value_check_threshold(self):
        self.assertEqual(value_check(0.53, 2.0, 1.8)[0], "Value: over 0.5 at 2.00")
        self.assertEqual(value_check(0.52, 2.0, 1.8)[0], "No value")


if __name__ == "__main__":
    unittest.main()
