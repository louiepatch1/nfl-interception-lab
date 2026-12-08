import unittest
from pathlib import Path

import pandas as pd

from weekly import PERCENT, PERCENT_FORMAT, as_percent, percent_column

WEEKLY = Path(__file__).resolve().parents[1] / "weekly.py"


class PercentFormatTests(unittest.TestCase):
    def test_percent_columns_show_one_decimal_place(self):
        self.assertEqual(PERCENT_FORMAT, "%.1f%%")
        self.assertEqual(PERCENT_FORMAT % 93.864, "93.9%")
        self.assertEqual(PERCENT["type_config"]["format"], "%.1f%%")
        column = percent_column(help="Explained.")
        self.assertEqual(column["type_config"]["format"], "%.1f%%")
        self.assertEqual(column["help"], "Explained.")

    def test_no_two_decimal_percent_format_left_in_the_app(self):
        self.assertNotIn('format="percent"', WEEKLY.read_text(encoding="utf-8"))

    def test_display_copy_is_scaled_not_rounded(self):
        stored = pd.DataFrame({"P(1+ INT)": [0.938642, 0.051234], "QB": ["A", "B"]})
        shown = as_percent(stored, ["P(1+ INT)", "Not a column"])
        self.assertAlmostEqual(shown["P(1+ INT)"].iloc[0], 93.8642, places=10)
        self.assertAlmostEqual(shown["P(1+ INT)"].iloc[1], 5.1234, places=10)
        self.assertEqual(list(shown.QB), ["A", "B"])
        self.assertEqual(list(stored["P(1+ INT)"]), [0.938642, 0.051234])


if __name__ == "__main__":
    unittest.main()
