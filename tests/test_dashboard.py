import unittest
from pathlib import Path
from unittest.mock import patch
from datetime import datetime, timezone
import pandas as pd
from streamlit.testing.v1 import AppTest

class DashboardTests(unittest.TestCase):
    def test_dashboard(self):
        year = datetime.now(timezone.utc).year
        rows = []
        games = []
        for week in range(1, 9):
            games.append(dict(season=year, week=week, game_type="REG", home_team="BUF", away_team="NYJ", home_qb_id="a", away_qb_id="b", home_score=21, away_score=14))
            for team, opp, pid in [("BUF","NYJ","a"),("NYJ","BUF","b")]:
                rows.append(dict(season=year, week=week, season_type="REG", position="QB", team=team, opponent_team=opp, player_id=pid, player_display_name=pid, attempts=30, interceptions=week%2, sacks_suffered=2))
        games.append(dict(season=year,week=9,game_type="REG",home_team="BUF",away_team="NYJ",home_qb_id="a",away_qb_id="b",home_score=None,away_score=None))
        with patch("pandas.read_parquet", side_effect=lambda url: pd.DataFrame(rows).assign(season=int(url.rsplit("_", 1)[-1].split(".")[0]))), patch("pandas.read_csv", return_value=pd.DataFrame(games)):
            app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=60).run()
            self.assertFalse(list(app.exception), str(list(app.exception)))
            app.radio[0].set_value("Schedule-matched starters only").run()
            self.assertFalse(list(app.exception), str(list(app.exception)))

    def test_fixtures_render_when_player_feed_is_unavailable(self):
        year = datetime.now(timezone.utc).year
        schedule = pd.DataFrame([dict(
            season=year, week=1, game_type="REG", home_team="BUF", away_team="NYJ",
            home_qb_id="a", away_qb_id="b", home_score=None, away_score=None,
        )])
        with patch("pandas.read_parquet", side_effect=OSError("Offline player feed")), patch(
            "pandas.read_csv", return_value=schedule,
        ):
            app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py").run()
            self.assertFalse(list(app.exception))
            self.assertEqual(app.tabs[4].label, "Fixture archive")
            self.assertEqual(app.tabs[4].dataframe[0].value.iloc[0]["home_team"], "BUF")
            app.radio[0].set_value("Schedule-matched starters only").run()
            self.assertFalse(list(app.exception))
            self.assertEqual(app.tabs[4].dataframe[0].value.iloc[0]["away_team"], "NYJ")


if __name__ == "__main__":
    unittest.main()
