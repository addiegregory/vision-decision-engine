"""
Measure the hole-card locator and reader on the real screenshots.

    python -m rdr2_advisor.ml.benchmark_hole_cards      # writes reports/hole_cards.json

Three checks, all on the four real screenshots of one hand:

    real        each screenshot as captured: corner error against the
                hand-marked points, and whether both cards are read
    resolution  the same screenshots shrunk to 2560x1080 and 1920x810, a
                stand-in for smaller monitors (shrunk copies, not native captures)
    jitter      seeded copies with the hand moved, turned, zoomed and relit, as
                it sways between captures; the marked points move with it

A view is "both read" when both cards come back right, "asked" when at least
one comes back unknown, and "wrong" when any card is named wrongly.
"""
import argparse
import json
import time

import cv2
import numpy as np

from rdr2_advisor.ml.hole_cards import find_corners, load_marked_points, read_hole_cards
from rdr2_advisor.ml.reader import CnnReader
from rdr2_advisor.paths import REPO_DIR, SCREENSHOT_DIR
from rdr2_advisor.vision.recognizer import CARD, load_templates
from rdr2_advisor.vision.regions import fractions_to_box, load_regions

REPORT_PATH = REPO_DIR / "reports" / "hole_cards.json"
SIZES = ((2560, 1080), (1920, 810))


def outcome(results, truth):
    named = [result.card for result in results if result.status == CARD]

    if any(card not in truth for card in named):
        return "wrong"

    return "both_read" if sorted(named) == sorted(truth) else "asked"


def corner_errors(image, regions, marked):
    """Distance in pixels from each marked corner to the nearest proposal."""
    corners = find_corners(image, regions)
    errors = []

    for point in marked.values():
        if not corners:
            errors.append(None)
            continue

        errors.append(min(
            max(np.hypot(*np.subtract(c.rank_point, point.rank_point)),
                np.hypot(*np.subtract(c.suit_point, point.suit_point)))
            for c in corners
        ))

    return errors


def tally(outcomes):
    return {name: outcomes.count(name) for name in ("both_read", "asked", "wrong")}


def jitter(image, regions, rng):
    """A copy with the hand moved, turned, zoomed and relit, plus the transform used.

    Only a window around the hand is changed, which is all the locator looks at.
    """
    height, width = image.shape[:2]
    x, y, w, h = fractions_to_box(regions["regions"]["player"], width, height)
    left, top = max(0, x - w // 2), max(0, y - h // 2)
    right, bottom = min(width, x + w + w // 2), min(height, y + h + h // 2)

    center = (x + w / 2, y + h / 2)
    matrix = cv2.getRotationMatrix2D(center, rng.uniform(-10, 10), rng.uniform(0.85, 1.15))
    matrix[:, 2] += rng.uniform(-0.04, 0.04, 2) * (w, h)

    # The same transform, written for the window's own coordinates.
    local = matrix.copy()
    local[:, 2] += matrix[:, :2] @ (left, top) - (left, top)
    window = cv2.warpAffine(
        image[top:bottom, left:right], local, (right - left, bottom - top),
        borderMode=cv2.BORDER_REPLICATE
    )
    light = window.astype(np.float32) * rng.uniform(0.7, 1.15)
    light += rng.normal(0, rng.uniform(0, 6), window.shape)

    copy = image.copy()
    copy[top:bottom, left:right] = np.clip(light, 0, 255).astype(np.uint8)

    return copy, matrix


def main(argv=None):
    parser = argparse.ArgumentParser(description="Benchmark the hole-card locator and reader.")
    parser.add_argument("--jitter", type=int, default=250, help="copies per screenshot")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    reader = CnnReader(load_templates().back)
    regions = load_regions()
    marked = load_marked_points()
    frames = {name: cv2.imread(str(SCREENSHOT_DIR / name)) for name in marked}
    rng = np.random.default_rng(args.seed)

    real, errors, times = [], [], []

    for name, image in frames.items():
        start = time.perf_counter()
        results = read_hole_cards(image, regions, reader)
        times.append((time.perf_counter() - start) * 1000)
        real.append(outcome(results, list(marked[name])))
        errors += corner_errors(image, regions, marked[name])

    resolution = {}

    for size in SIZES:
        outcomes = []

        for name, image in frames.items():
            small = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
            outcomes.append(outcome(read_hole_cards(small, regions, reader), list(marked[name])))

        resolution[f"{size[0]}x{size[1]}"] = tally(outcomes)

    jittered, jitter_errors = [], []

    for name, image in frames.items():
        for _ in range(args.jitter):
            copy, matrix = jitter(image, regions, rng)
            moved = {
                card: type(point)(
                    tuple(matrix[:, :2] @ point.rank_point + matrix[:, 2]),
                    tuple(matrix[:, :2] @ point.suit_point + matrix[:, 2])
                )
                for card, point in marked[name].items()
            }
            jittered.append(outcome(read_hole_cards(copy, regions, reader), list(marked[name])))
            jitter_errors += corner_errors(copy, regions, moved)

    found = [error for error in jitter_errors if error is not None and error <= 8]
    report = {
        "real": {
            "views": len(real), **tally(real),
            "corner_error_px": {
                "mean": round(float(np.mean(errors)), 2),
                "worst": round(float(max(errors)), 2)
            },
            "median_ms": round(float(np.median(times)), 1)
        },
        "resolution": resolution,
        "jitter": {
            "views": len(jittered), "seed": args.seed, **tally(jittered),
            "corners_found_within_8px": round(len(found) / len(jitter_errors), 4),
            "median_corner_error_px": round(float(np.median(found)), 2)
        }
    }

    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
