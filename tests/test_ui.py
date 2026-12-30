import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ui


class PageTest(unittest.TestCase):
    def test_page_has_one_run_button_and_hides_outside_files(self):
        app = ui.App(
            ui.main, "t", "", Path(__file__).resolve().parents[1] / "ui-runs-test"
        )
        self.assertEqual(len(app.cmds), 1)
        self.assertIn("Run", app.page())
        self.assertIsNone(app.file("../../etc/passwd"))


if __name__ == "__main__":
    unittest.main()
