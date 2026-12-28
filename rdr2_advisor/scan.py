"""
Read the whole poker table from one screenshot.

    python -m rdr2_advisor.scan shot.png            # print what the scanner sees
    python -m rdr2_advisor.scan --benchmark         # score every labeled screenshot

A scan reads the five community slots and the player's two cards with the CNN,
then checks the result as a whole: the same card can't appear twice, and the
board is dealt left to right, so a face-down card can't come before a dealt
one. Anything that fails a check comes back as unknown, so the person is asked
instead of being given advice built on a misread card.
"""
import argparse
import json
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np

from rdr2_advisor.ml.hole_cards import read_hole_cards
from rdr2_advisor.ml.reader import CnnReader
from rdr2_advisor.paths import REPO_DIR, SCREENSHOT_DIR
from rdr2_advisor.vision.evaluate import expected_slots, read_labels
from rdr2_advisor.vision.recognizer import BACK, CARD, EMPTY, UNKNOWN, load_templates
from rdr2_advisor.vision.regions import load_regions

REPORT_PATH = REPO_DIR / "reports" / "scan.json"
SUITS = {"H": "\u2665", "D": "\u2666", "C": "\u2663", "S": "\u2660"}
SIZES = ((3840, 1620), (2560, 1080), (1920, 810))


def pretty(code):
    """'10S' -> '10♠'"""
    return code[:-1] + SUITS[code[-1]]


@dataclass(frozen=True)
class TableScan:
    hand: list          # the player's two cards, left to right (SlotResults)
    board: list         # the five community slots, left to right (SlotResults)
    milliseconds: float

    def cards(self, results):
        return [result.card for result in results if result.status == CARD]

    @property
    def to_check(self):
        """Places the person should confirm, such as ('hand', 0) or ('board', 3)."""
        return [
            (where, index)
            for where, results in (("hand", self.hand), ("board", self.board))
            for index, result in enumerate(results)
            if result.status == UNKNOWN
        ]

    def summary(self):
        if all(result.status == EMPTY for result in self.board):
            return "Table not visible"

        def show(results):
            return " ".join(pretty(r.card) if r.status == CARD else "?" for r in results
                            if r.status != BACK) or "none yet"

        undealt = sum(result.status == BACK for result in self.board)
        coming = f" ({undealt} to come)" if undealt else ""

        return f"Your cards: {show(self.hand)} | Board: {show(self.board)}{coming}"


def check_table(hand, board):
    """Turn anything impossible about the whole table into a question."""
    hand, board = list(hand), list(board)
    seen = {}

    for where, results in (("hand", hand), ("board", board)):
        for index, result in enumerate(results):
            if result.status == CARD:
                seen.setdefault(result.card, []).append((results, index))

    for card, places in seen.items():
        if len(places) > 1:
            for results, index in places:
                results[index] = replace(
                    results[index], status=UNKNOWN, card=None, confidence=0.0,
                    detail=f"read as {card}, which appears twice"
                )

    # The board is dealt left to right: a face-down card before a dealt one is a misread.
    last_dealt = max((i for i, r in enumerate(board) if r.status in (CARD, UNKNOWN)), default=-1)

    for index in range(last_dealt):
        if board[index].status == BACK:
            board[index] = replace(
                board[index], status=UNKNOWN, detail="face-down card before a dealt one"
            )

    return hand, board


class TableScanner:
    """Loads the CNN once, then reads screenshots."""

    def __init__(self, reader=None, regions=None):
        self.reader = reader or CnnReader(load_templates().back)
        self.regions = regions or load_regions()

    def scan(self, image):
        start = time.perf_counter()
        board = self.reader.read_board(image, self.regions)

        if all(result.status == EMPTY for result in board):
            hand = [replace(board[0], detail="HUD not visible")] * 2
        else:
            hand = read_hole_cards(image, self.regions, self.reader)

        hand, board = check_table(hand, board)

        return TableScan(hand, board, (time.perf_counter() - start) * 1000)


def score(scan, label):
    """Count each of the 7 places as correct, asked or wrong against a label."""
    expected = label["player"] + expected_slots(label["community"])
    counts = {"correct": 0, "asked": 0, "wrong": 0}

    for truth, result in zip(expected, scan.hand + scan.board, strict=True):
        if result.status == UNKNOWN:
            counts["asked"] += 1
        elif (truth == "BACK" and result.status == BACK) or result.card == truth:
            counts["correct"] += 1
        else:
            counts["wrong"] += 1

    return counts


def benchmark(scanner):
    """Score every labeled screenshot at three screen sizes and write reports/scan.json."""
    labels = [label for label in read_labels() if (SCREENSHOT_DIR / label["filename"]).exists()]
    report = {"screenshots": len(labels), "sizes": {}}

    for size in SIZES:
        totals = {"correct": 0, "asked": 0, "wrong": 0}
        perfect, times = 0, []

        for label in labels:
            image = cv2.imread(str(SCREENSHOT_DIR / label["filename"]))

            if image.shape[1::-1] != size:
                image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)

            scan = scanner.scan(image)
            counts = score(scan, label)
            perfect += counts["correct"] == 7
            times.append(scan.milliseconds)

            for name, count in counts.items():
                totals[name] += count

        report["sizes"][f"{size[0]}x{size[1]}"] = {
            "places": 7 * len(labels), **totals,
            "whole_table_right": f"{perfect}/{len(labels)}",
            "median_ms": round(float(np.median(times)), 1)
        }

    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Read the poker table from a screenshot.")
    parser.add_argument("screenshot", type=Path, nargs="?")
    parser.add_argument("--benchmark", action="store_true", help="score the labeled screenshots")
    args = parser.parse_args(argv)
    scanner = TableScanner()

    if args.benchmark:
        print(json.dumps(benchmark(scanner), indent=2))
        return

    if args.screenshot is None:
        parser.error("give a screenshot, or use --benchmark")

    image = cv2.imread(str(args.screenshot))

    if image is None:
        sys.exit(f"Could not open {args.screenshot}")

    scan = scanner.scan(image)
    print(f"{scan.summary()}   [{scan.milliseconds:.0f} ms]")

    for where, index in scan.to_check:
        result = (scan.hand if where == "hand" else scan.board)[index]
        print(f"  check {where} card {index + 1}: {result.detail}")


if __name__ == "__main__":
    main()
