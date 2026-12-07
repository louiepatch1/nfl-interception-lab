import re
import unittest
from pathlib import Path

README = Path(__file__).resolve().parents[1] / "README.md"


class ReadmeAutopilotSectionTest(unittest.TestCase):
    def section_text(self):
        text = README.read_text(encoding="utf-8")
        match = re.search(r"^## How autopilot works\n(.*?)(?=^## |\Z)", text, re.S | re.M)
        self.assertIsNotNone(match, "README is missing the 'How autopilot works' section")
        return match.group(1).strip()

    def test_section_has_five_to_ten_sentences(self):
        sentences = [s for s in re.split(r"(?<=[.!?])\s+", self.section_text()) if s.strip()]
        self.assertGreaterEqual(len(sentences), 5)
        self.assertLessEqual(len(sentences), 10)

    def test_section_covers_the_whole_loop_and_pausing(self):
        text = self.section_text().lower()
        for phrase in ("`ready`", "claude", "codex", "test", "merge", "pause"):
            self.assertIn(phrase, text)


if __name__ == "__main__":
    unittest.main()
