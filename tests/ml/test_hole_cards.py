import unittest

import cv2
import numpy as np

from rdr2_advisor.ml.hole_cards import find_corners, find_glyphs, load_marked_points, straighten
from rdr2_advisor.paths import SCREENSHOT_DIR
from rdr2_advisor.vision.recognizer import CARD, UNKNOWN
from rdr2_advisor.vision.regions import load_regions

try:
    import onnxruntime  # noqa: F401  (only checking that it is installed)

    from rdr2_advisor.ml.hole_cards import read_hole_cards
    from rdr2_advisor.ml.reader import CnnReader
    from rdr2_advisor.vision.recognizer import load_templates
except ImportError:
    CnnReader = None

PAPER = (150, 170, 180)
INK = (30, 30, 30)


def paper_with(marks):
    """A patch of dim card paper with dark marks drawn by each function in marks."""
    patch = np.full((200, 200, 3), PAPER, np.uint8)

    for mark in marks:
        mark(patch)

    return patch


class TestLocator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.regions = load_regions()
        cls.marked = load_marked_points()
        cls.frames = {name: cv2.imread(str(SCREENSHOT_DIR / name)) for name in cls.marked}

    def test_every_marked_corner_is_proposed_within_3_pixels(self):
        for name, image in self.frames.items():
            corners = find_corners(image, self.regions)

            for card, point in self.marked[name].items():
                with self.subTest(file=name, card=card):
                    error = min(
                        max(np.hypot(*np.subtract(c.rank_point, point.rank_point)),
                            np.hypot(*np.subtract(c.suit_point, point.suit_point)))
                        for c in corners
                    )
                    self.assertLess(error, 3)

    def test_proposals_stay_few(self):
        for name, image in self.frames.items():
            with self.subTest(file=name):
                self.assertLessEqual(len(find_corners(image, self.regions)), 4)

    def test_a_split_glyph_counts_once(self):
        def ten(patch):
            cv2.rectangle(patch, (80, 60), (85, 96), INK, -1)          # the 1
            cv2.ellipse(patch, (102, 78), (9, 18), 0, 0, 360, INK, 5)  # the 0, 8 px away

        self.assertEqual(len(find_glyphs(paper_with([ten]), 1.0)), 1)

    def test_blank_paper_has_no_glyphs(self):
        self.assertEqual(find_glyphs(paper_with([]), 1.0), [])


@unittest.skipIf(CnnReader is None, "needs onnxruntime (pip install -e .[onnx])")
class TestReadHoleCards(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reader = CnnReader(load_templates().back)
        cls.regions = load_regions()
        cls.marked = load_marked_points()

    def test_reads_both_cards_left_to_right(self):
        for name, truth in self.marked.items():
            with self.subTest(file=name):
                image = cv2.imread(str(SCREENSHOT_DIR / name))
                results = read_hole_cards(image, self.regions, self.reader)

                self.assertEqual([r.status for r in results], [CARD, CARD])
                self.assertEqual([r.card for r in results], list(truth))

    def test_proposals_that_are_not_corners_are_rejected(self):
        for name, truth in self.marked.items():
            image = cv2.imread(str(SCREENSHOT_DIR / name))

            for corner in find_corners(image, self.regions):
                near = any(
                    np.hypot(*np.subtract(corner.rank_point, point.rank_point)) < 8
                    for point in truth.values()
                )

                if not near:
                    with self.subTest(file=name, at=corner.rank_point):
                        slot = straighten(image, corner.rank_point, corner.suit_point)
                        result = self.reader.decide(slot, self.reader.probabilities(slot[None])[0])
                        self.assertNotEqual(result.status, CARD)

    def test_no_hand_means_two_questions(self):
        empty = np.full((1620, 3840, 3), 40, np.uint8)
        results = read_hole_cards(empty, self.regions, self.reader)

        self.assertEqual([r.status for r in results], [UNKNOWN, UNKNOWN])
        self.assertIn("not found", results[0].detail)


if __name__ == "__main__":
    unittest.main()
