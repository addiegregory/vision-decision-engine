"""
Find and read the two cards in the player's hand.

The hole cards are tilted, overlap, sway between captures and use a darker,
older card design than the board. Reading them takes two stages, like a small
two-stage detector:

1. Propose. Find ink blobs on the card paper (dark marks brighter paper
   surrounds), keep the ones sized like a corner index, and pair each rank with
   a suit just below it. A pair fixes the corner's position, angle and scale.
2. Verify. Straighten each proposed corner into the layout of a board slot and
   let the CNN read it. Only confident readings are kept, so a big pip or a
   smudge that happens to look like a corner is dropped instead of misread.

data/hole_card_points.csv holds hand-marked corners, used only to measure the
locator.
"""
import csv
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from rdr2_advisor.paths import DATA_DIR
from rdr2_advisor.vision.glyphs import SLOT_HEIGHT, SLOT_WIDTH
from rdr2_advisor.vision.recognizer import CARD, UNKNOWN, SlotResult
from rdr2_advisor.vision.regions import fractions_to_box

POINTS_PATH = DATA_DIR / "hole_card_points.csv"

RANK_CENTER = np.array((48.0, 49.0))
SUIT_CENTER = np.array((48.0, 105.0))
HALF_STRIP = 22             # past this is the big pip, the other card or the table
PAPER = (226, 238, 245)     # BGR paper color of the community cards

# Sizes measured at a screen height of 1620 pixels, scaled for other screens.
REFERENCE_HEIGHT = 1620
INDEX_GAP = 44              # rank center to suit center
BACKGROUND_KERNEL = 45      # wider than any index glyph
INK_CONTRAST = 45           # how much darker than the paper around it
MIN_PAPER = 110             # the surroundings must be card paper, not glove or table
GLYPH_AREA = (250, 1200)    # a corner index; big pips are about 2,000
GLYPH_WIDTH = 55
GLYPH_HEIGHT = (20, 55)
SEARCH_MARGIN = 0.15        # look this far past the saved box, because the hand sways
MIN_PIECE = 20             # smaller specks are noise
JOIN_GAP = 12               # widest gap inside one glyph, like the 1 and 0 of a 10


@dataclass(frozen=True)
class Corner:
    rank_point: tuple[float, float]     # full-screenshot pixels
    suit_point: tuple[float, float]


def straighten(image, rank_point, suit_point):
    """Return a slot-sized picture of one hole-card corner."""
    rank_point, suit_point = np.asarray(rank_point, float), np.asarray(suit_point, float)
    across = suit_point - rank_point
    goal = SUIT_CENTER - RANK_CENTER

    # Rotation and scale that carry the rank-to-suit line onto the slot's.
    turn = complex(*goal) / complex(*across)
    matrix = np.array([[turn.real, -turn.imag, 0.0], [turn.imag, turn.real, 0.0]])
    matrix[:, 2] = RANK_CENTER - matrix[:, :2] @ rank_point
    slot = cv2.warpAffine(
        image, matrix, (SLOT_WIDTH, SLOT_HEIGHT), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE
    )

    # Brighten the dim paper to the color the readers know, and blank the rest.
    middle = round(RANK_CENTER[0])
    strip = slot[20:130, middle - HALF_STRIP:middle + HALF_STRIP]
    paper = np.percentile(strip.reshape(-1, 3), 75, axis=0)
    slot = np.clip(slot * (np.array(PAPER) / np.maximum(paper, 1)), 0, 255).astype(np.uint8)
    slot[:, :middle - HALF_STRIP] = PAPER
    slot[:, middle + HALF_STRIP:] = PAPER
    slot[:22] = PAPER

    return slot


def odd(value):
    return max(3, int(round(value)) | 1)


def side_by_side(a, b, scale):
    """True when two blobs look like two halves of one glyph, such as a 1 and a 0."""
    (ax, ay, aw, ah), (bx, by, bw, bh) = a, b
    overlap = min(ay + ah, by + bh) - max(ay, by)
    gap = max(bx - (ax + aw), ax - (bx + bw))

    return (
        overlap >= 0.6 * min(ah, bh)
        and 0.7 <= ah / bh <= 1.4
        and gap <= JOIN_GAP * scale
        and max(ax + aw, bx + bw) - min(ax, bx) <= GLYPH_WIDTH * scale
    )


def find_glyphs(crop, scale):
    """Centers of ink blobs sized like a corner index, as (x, y) in crop pixels."""
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (odd(BACKGROUND_KERNEL * scale),) * 2)
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    ink = (background.astype(np.int16) - gray > INK_CONTRAST) & (background > MIN_PAPER)

    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    blobs = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= MIN_PIECE * scale * scale]

    # Join pieces that belong to one glyph, such as the 1 and the 0 of a 10.
    group = {i: i for i in blobs}

    for a in blobs:
        for b in blobs:
            if a < b and side_by_side(stats[a, :4], stats[b, :4], scale):
                group[b] = group[a]

    low, high = (area * scale * scale for area in GLYPH_AREA)
    glyphs = []

    for root in set(group.values()):
        ys, xs = np.nonzero(np.isin(labels, [i for i in blobs if group[i] == root]))

        if not low <= len(xs) <= high:
            continue

        width, height = np.ptp(xs) + 1, np.ptp(ys) + 1

        short, tall = (limit * scale for limit in GLYPH_HEIGHT)

        if width <= GLYPH_WIDTH * scale and short <= height <= tall:
            glyphs.append((float(xs.mean()), float(ys.mean())))

    return glyphs


def find_corners(image, regions):
    """Propose every rank-above-suit pair in the player's region."""
    height, width = image.shape[:2]
    scale = height / REFERENCE_HEIGHT
    x, y, w, h = fractions_to_box(regions["regions"]["player"], width, height)
    left, top = max(0, round(x - SEARCH_MARGIN * w)), max(0, round(y - SEARCH_MARGIN * h))
    right = min(width, round(x + w + SEARCH_MARGIN * w))
    bottom = min(height, round(y + h + SEARCH_MARGIN * h))
    glyphs = find_glyphs(image[top:bottom, left:right], scale)
    gap = INDEX_GAP * scale
    corners = []

    for rank_x, rank_y in glyphs:
        for suit_x, suit_y in glyphs:
            down, across = suit_y - rank_y, suit_x - rank_x

            # The suit sits under the rank; allow for the hand's tilt and zoom.
            if 0.65 * gap <= down <= 1.35 * gap and abs(across) <= 0.6 * down:
                corners.append(Corner((left + rank_x, top + rank_y), (left + suit_x, top + suit_y)))

    return corners


def read_hole_cards(image, regions, reader):
    """Read the player's two cards, left to right, as SlotResults.

    reader is a CnnReader. A card that can't be found or read confidently comes
    back as UNKNOWN, so the person is asked instead of being given a guess.
    """
    readings = []

    for corner in find_corners(image, regions):
        slot = straighten(image, corner.rank_point, corner.suit_point)
        readings.append((corner, reader.decide(slot, reader.probabilities(slot[None])[0])))

    confident = sorted(
        (item for item in readings if item[1].status == CARD),
        key=lambda item: -item[1].confidence
    )
    chosen = []

    for corner, result in confident:
        used = {point for kept, _ in chosen for point in (kept.rank_point, kept.suit_point)}
        clash = corner.rank_point in used or corner.suit_point in used

        if not clash and all(result.card != kept.card for _, kept in chosen) and len(chosen) < 2:
            chosen.append((corner, result))

    chosen.sort(key=lambda item: item[0].rank_point[0])
    results = [result for _, result in chosen]

    while len(results) < 2:
        unsure = [result for _, result in readings if result.status == UNKNOWN]
        detail = unsure[0].detail if unsure else "card corner not found"
        results.append(SlotResult(UNKNOWN, None, 0.0, detail))

    return results


def load_hole_cards(screenshot_dir, points_path=POINTS_PATH):
    """Return [(filename, card code, straightened slot)] for every marked corner."""
    corners = []

    with open(points_path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            image = cv2.imread(str(Path(screenshot_dir) / row["filename"]))

            if image is None:
                continue

            rank_point = (float(row["rank_x"]), float(row["rank_y"]))
            suit_point = (float(row["suit_x"]), float(row["suit_y"]))
            slot = straighten(image, rank_point, suit_point)
            corners.append((row["filename"], row["card"], slot))

    return corners


def load_marked_points(points_path=POINTS_PATH):
    """Return {filename: {card: Corner}} from the hand-marked file."""
    marked = {}

    with open(points_path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            marked.setdefault(row["filename"], {})[row["card"]] = Corner(
                (float(row["rank_x"]), float(row["rank_y"])),
                (float(row["suit_x"]), float(row["suit_y"]))
            )

    return marked
