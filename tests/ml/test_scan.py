import unittest

import cv2
import numpy as np

from rdr2_advisor.paths import SCREENSHOT_DIR
from rdr2_advisor.vision.recognizer import BACK, CARD, EMPTY, UNKNOWN, SlotResult

try:
    import onnxruntime  # noqa: F401  (only checking that it is installed)

    from rdr2_advisor.scan import TableScan, TableScanner, check_table, pretty
except ImportError:
    TableScanner = None

EXPECTED = {
    "preflop": "Your cards: 4\u2660 2\u2663 | Board: none yet (5 to come)",
    "flop": "Your cards: 4\u2660 2\u2663 | Board: Q\u2666 10\u2660 7\u2660 (2 to come)",
    "turn": "Your cards: 4\u2660 2\u2663 | Board: Q\u2666 10\u2660 7\u2660 6\u2666 (1 to come)",
    "river": "Your cards: 4\u2660 2\u2663 | Board: Q\u2666 10\u2660 7\u2660 6\u2666 8\u2660"
}


def card(code):
    return SlotResult(CARD, code, 0.99, f"{code} read by the network")


def back():
    return SlotResult(BACK, None, 0.9, "face-down card")


@unittest.skipIf(TableScanner is None, "needs onnxruntime (pip install -e .[onnx])")
class TestCheckTable(unittest.TestCase):
    def test_a_card_seen_twice_becomes_two_questions(self):
        hand, board = check_table([card("QD"), card("2C")], [card("QD")] + [back()] * 4)

        self.assertEqual(hand[0].status, UNKNOWN)
        self.assertEqual(board[0].status, UNKNOWN)
        self.assertIn("appears twice", board[0].detail)
        self.assertEqual(hand[1].status, CARD)

    def test_a_back_before_a_dealt_card_becomes_a_question(self):
        board = [card("QD"), back(), card("7S"), back(), back()]
        _, board = check_table([card("4S"), card("2C")], board)

        self.assertEqual([r.status for r in board], [CARD, UNKNOWN, CARD, BACK, BACK])

    def test_a_sensible_table_is_left_alone(self):
        hand = [card("4S"), card("2C")]
        board = [card("QD"), card("10S"), card("7S"), back(), back()]

        self.assertEqual(check_table(hand, board), (hand, board))

    def test_summary_marks_unknown_places(self):
        unknown = SlotResult(UNKNOWN, None, 0.0, "rank unclear")
        board = [card("QD"), unknown, card("7S"), back(), back()]
        scan = TableScan([card("4S"), unknown], board, 1.0)

        self.assertEqual(
            scan.summary(), "Your cards: 4\u2660 ? | Board: Q\u2666 ? 7\u2660 (2 to come)"
        )
        self.assertEqual(scan.to_check, [("hand", 1), ("board", 1)])
        self.assertEqual(pretty("10H"), "10\u2665")


@unittest.skipIf(TableScanner is None, "needs onnxruntime (pip install -e .[onnx])")
class TestScanner(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scanner = TableScanner()

    def test_reads_every_screenshot(self):
        for stage, summary in EXPECTED.items():
            with self.subTest(stage=stage):
                image = cv2.imread(str(SCREENSHOT_DIR / f"hand01_{stage}_full.png"))
                scan = self.scanner.scan(image)

                self.assertEqual(scan.summary(), summary)
                self.assertEqual(scan.to_check, [])

    def test_reads_a_smaller_screen(self):
        for stage, summary in EXPECTED.items():
            with self.subTest(stage=stage):
                image = cv2.imread(str(SCREENSHOT_DIR / f"hand01_{stage}_full.png"))
                small = cv2.resize(image, (1920, 810), interpolation=cv2.INTER_AREA)

                self.assertEqual(self.scanner.scan(small).summary(), summary)

    def test_hidden_table(self):
        scan = self.scanner.scan(np.full((1620, 3840, 3), 35, np.uint8))

        self.assertEqual(scan.summary(), "Table not visible")
        self.assertTrue(all(r.status == EMPTY for r in scan.board))


if __name__ == "__main__":
    unittest.main()
