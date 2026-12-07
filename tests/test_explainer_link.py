import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app.py"
URL = "https://claude.ai/artifact/FvcSjSeN8Fq4EnZysckV8N"


class ExplainerLinkTests(unittest.TestCase):
    def test_link_text_and_url_are_in_app(self):
        source = APP.read_text(encoding="utf-8")
        self.assertIn("How this works", source)
        self.assertIn(URL, source)

    def test_link_shows_under_title_above_tabs(self):
        # The link is rendered before the tabs, so it appears whichever tab is open.
        with patch("pandas.read_parquet", side_effect=OSError("offline")), patch(
            "pandas.read_csv", return_value=pd.DataFrame(),
        ):
            app = AppTest.from_file(APP, default_timeout=60).run()
        self.assertEqual(app.title[0].value, "NFL Interception Lab")
        link = f"New here? [How this works]({URL}), a plain-English guide to the model and the table."
        self.assertIn(link, [m.value for m in app.markdown])
        main = list(app.main)
        link_index = next(i for i, el in enumerate(main) if getattr(el, "value", None) == link)
        title_index = next(i for i, el in enumerate(main) if getattr(el, "value", None) == "NFL Interception Lab")
        self.assertLess(title_index, link_index)


if __name__ == "__main__":
    unittest.main()
