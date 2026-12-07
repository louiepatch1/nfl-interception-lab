import unittest
from datetime import datetime, timezone

import pandas as pd

import copy

from odds import CLOSING_WINDOW, capture, closing_captured, market_view, name_key, parse_event, repair_game_ids
from starters import incumbent_outcomes, injury_category, start_rates, validate_start_rates


class StarterTests(unittest.TestCase):
    def test_categories(self):
        self.assertEqual(injury_category("Questionable", None), "Questionable")
        self.assertEqual(injury_category(None, "Did Not Participate In Practice"), "Not listed, missed practice")
        self.assertEqual(injury_category(None, None), "Not listed")

    def test_incumbent_outcomes_and_rates(self):
        starts = pd.DataFrame(dict(season=2020, team=["OAK"] * 3, week=[1, 2, 3], player_id=["a", "a", "b"]))
        injuries = pd.DataFrame([dict(season=2020, week=3, team="LV", gsis_id="a", report_status="Out", practice_status=None)])
        outcomes = incumbent_outcomes(starts, injuries)
        self.assertEqual(outcomes.started.tolist(), [1, 0])
        self.assertEqual(outcomes["Injury category"].tolist(), ["Not listed", "Out"])
        rates = start_rates(outcomes).set_index("Injury category")
        self.assertAlmostEqual(rates.at["Out", "Chance of starting"], 1 / 3)
        self.assertAlmostEqual(rates.at["Not listed", "Chance of starting"], 2 / 3)

    def test_validation_uses_only_earlier_seasons(self):
        outcomes = pd.DataFrame(dict(season=[2020, 2020, 2021], started=[1, 0, 1],
                                     **{"Injury category": ["Not listed", "Out", "Not listed"]}))
        result = validate_start_rates(outcomes, 2021).set_index("Forecast")
        self.assertAlmostEqual(result.at["By injury category", "Brier"], (1 - 2 / 3) ** 2)
        self.assertAlmostEqual(result.at["One overall rate", "Brier"], 0.25)


EVENT = {
    "id": "evt1", "commence_time": "2026-12-13T18:00:00Z", "home_team": "Baltimore Ravens", "away_team": "Tampa Bay Buccaneers",
    "bookmakers": [{"key": "fanduel", "markets": [{"key": "player_pass_interceptions", "last_update": "2026-12-10T19:00:05Z", "outcomes": [
        {"name": "Over", "description": "Baker Mayfield", "price": 1.95, "point": 0.5},
        {"name": "Under", "description": "Baker Mayfield", "price": 1.87, "point": 0.5},
        {"name": "Over", "description": "Jacoby Brissett", "price": 2.1, "point": 0.5},
    ]}]}],
}
SCHEDULE = pd.DataFrame([dict(game_id="2026_14_TB_BAL", season=2026, week=14, gameday="2026-12-13", gametime="13:00",
                              home_team="BAL", away_team="TB")])
ROSTER = pd.DataFrame([dict(player_id="00-1", player_name="Baker Mayfield", team="TB")])


class OddsTests(unittest.TestCase):
    def test_evening_kickoff_after_midnight_utc_still_matches(self):
        schedule = pd.DataFrame([dict(game_id="2026_13_DAL_SEA", gameday="2026-12-07", home_team="SEA", away_team="DAL")])
        event = dict(copy.deepcopy(EVENT), home_team="Seattle Seahawks", away_team="Dallas Cowboys", commence_time="2026-12-08T01:15:00Z")
        roster = pd.DataFrame([dict(player_id="00-2", player_name="Dak Prescott", team="DAL")])
        event["bookmakers"][0]["markets"][0]["outcomes"] = [
            {"name": "Over", "description": "Dak Prescott", "price": 1.69, "point": 0.5},
            {"name": "Under", "description": "Dak Prescott", "price": 2.13, "point": 0.5}]
        rows = parse_event(event, schedule, roster, "2026-12-07T19:45:55Z")
        self.assertEqual(rows[0]["game_id"], "2026_13_DAL_SEA")

    def test_repair_fills_missing_game_ids(self):
        schedule = pd.DataFrame([dict(game_id="2026_13_DAL_SEA", gameday="2026-12-07", home_team="SEA", away_team="DAL")])
        odds = pd.DataFrame([dict(game_id=None, team="DAL", commence_time="2026-12-08T01:15:00Z")])
        self.assertEqual(repair_game_ids(odds, schedule).game_id.iloc[0], "2026_13_DAL_SEA")

    def test_name_key_ignores_suffixes_and_accents(self):
        self.assertEqual(name_key("Michael Penix Jr."), "michael penix")
        self.assertEqual(name_key("Gardner Minshew II"), name_key("Gardner Minshew"))

    def test_parse_keeps_only_paired_quotes_and_maps_ids(self):
        rows = pd.DataFrame(parse_event(EVENT, SCHEDULE, ROSTER, "2026-12-10T19:01:00Z"))
        self.assertEqual(len(rows), 1)
        row = rows.iloc[0]
        self.assertEqual((row.game_id, row.player_id, row.team, row.sportsbook), ("2026_14_TB_BAL", "00-1", "TB", "fanduel"))
        self.assertEqual((row.over_decimal, row.under_decimal), (1.95, 1.87))

    def test_capture_skips_started_and_distant_games(self):
        calls = []

        class Reply:
            def __init__(self, body):
                self.body, self.status_code, self.headers = body, 200, {"x-requests-remaining": "480"}

            def json(self):
                return self.body

            def raise_for_status(self):
                pass

        def get(url, params, timeout):
            calls.append(url)
            if url.endswith("/events"):
                return Reply([EVENT, dict(EVENT, id="old", commence_time="2026-12-01T18:00:00Z"),
                              dict(EVENT, id="far", commence_time="2026-12-30T18:00:00Z")])
            return Reply(EVENT)

        rows, remaining = capture("key", SCHEDULE, ROSTER, now=datetime(2026, 12, 10, 19, tzinfo=timezone.utc), get=get)
        self.assertEqual(len(rows), 1)
        self.assertEqual(remaining, "480")
        self.assertEqual(sum("/odds" in c for c in calls), 1)

    def test_closing_capture_only_fetches_games_within_the_hour_once(self):
        calls = []

        class Reply:
            def __init__(self, body):
                self.body, self.status_code, self.headers = body, 200, {}

            def json(self):
                return self.body

            def raise_for_status(self):
                pass

        soon = dict(EVENT, id="soon", commence_time="2026-12-13T18:00:00Z")
        done = dict(EVENT, id="done", commence_time="2026-12-13T18:00:00Z")
        later = dict(EVENT, id="later", commence_time="2026-12-13T21:05:00Z")

        def get(url, params, timeout):
            calls.append(url)
            return Reply([soon, done, later]) if url.endswith("/events") else Reply(soon)

        capture("key", SCHEDULE, ROSTER, now=datetime(2026, 12, 13, 17, 35, tzinfo=timezone.utc), get=get,
                within=CLOSING_WINDOW, skip_events={"done"})
        self.assertEqual([c for c in calls if "/odds" in c], [c for c in calls if "/soon/odds" in c])
        self.assertEqual(sum("/odds" in c for c in calls), 1)
        saved = pd.DataFrame([dict(event_id="done", commence_time="2026-12-13T18:00:00Z", captured_at_utc="2026-12-13T17:36:00Z"),
                              dict(event_id="early", commence_time="2026-12-13T18:00:00Z", captured_at_utc="2026-12-10T19:00:00Z")])
        self.assertEqual(closing_captured(saved), {"done"})

    def test_market_view_uses_latest_pregame_quote_and_removes_margin(self):
        odds = pd.DataFrame([
            dict(game_id="g", player_id="p", sportsbook="a", point=0.5, quoted_at_utc="2026-12-10T19:00:00Z", over_decimal=2.0, under_decimal=1.8),
            dict(game_id="g", player_id="p", sportsbook="a", point=0.5, quoted_at_utc="2026-12-13T17:00:00Z", over_decimal=1.9, under_decimal=1.9),
            dict(game_id="g", player_id="p", sportsbook="a", point=0.5, quoted_at_utc="2026-12-13T19:00:00Z", over_decimal=3.0, under_decimal=1.3),
        ])
        kickoffs = pd.DataFrame([dict(game_id="g", kickoff=pd.Timestamp("2026-12-13 13:00", tz="America/New_York"))])
        view = market_view(odds, kickoffs).iloc[0]
        self.assertAlmostEqual(view["Market P(1+ INT)"], 0.5)
        self.assertEqual(view.Books, 1)


if __name__ == "__main__":
    unittest.main()


class RosterTests(unittest.TestCase):
    def test_roster_handles_feed_with_both_name_columns(self):
        from unittest.mock import patch
        import capture_odds
        depth = pd.DataFrame([dict(team="TB", gsis_id="00-1", player_name="Baker Mayfield", pos_rank=1, dt=None)])
        stats = pd.DataFrame([dict(player_id="00-1", player_name="B.Mayfield", player_display_name="Baker Mayfield", team="TB")])
        with patch.object(capture_odds, "load_depth_chart", return_value=depth), \
                patch.object(capture_odds, "load_player_stats", return_value=(stats, None)):
            roster = capture_odds.roster(2026)
        self.assertEqual(list(roster.columns), ["player_id", "player_name", "team"])
        self.assertEqual(len(roster), 1)
