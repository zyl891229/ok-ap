"""Read physical party numbers, independent of the active character or portrait order."""

import json
from pathlib import Path

import cv2
import numpy as np

_LAYOUT = json.loads((Path(__file__).resolve().parents[2] / "assets/playcover/slot_digits.json").read_text())
_WIDTH = _LAYOUT["width"]
_DIGITS = [((np.array(rows)[:, None] >> np.arange(_WIDTH)) & 1).astype("uint8") for rows in _LAYOUT["digits"]]


def read_slot(frame, portrait=None):
    """Match the number on the active HP bar or beside a reserve portrait."""
    if not isinstance(frame, np.ndarray) or frame.ndim != 3:
        return None
    h, w = frame.shape[:2]
    scale = w / 1920
    if portrait is None:
        x, bottom = _LAYOUT["active"]
        cx, cy = x * scale, h - bottom * scale
    else:
        dx, dy = _LAYOUT["offset"]
        cx, cy = portrait[0] + dx * scale, portrait[1] + dy * scale
    radius = round(13 * scale)
    x, y = round(cx), round(cy)
    if radius < 6 or x < radius or y < radius or x + radius > w or y + radius > h:
        return None
    region = frame[y - radius : y + radius, x - radius : x + radius, :3]
    gray = cv2.resize(region.min(axis=2), (26, 26), interpolation=cv2.INTER_LINEAR)
    mask = (gray > 155).astype("uint8")
    scores = sorted(
        ((cv2.matchTemplate(mask, digit, cv2.TM_CCORR_NORMED).max(), i) for i, digit in enumerate(_DIGITS, 1)),
        reverse=True,
    )
    best, number = scores[0]
    if best >= 0.77 and best - scores[1][0] >= 0.065:
        return number
    return None


def party_slots(frame):
    """Return the active number and reserve numbers in physical row order."""
    active = read_slot(frame)
    if active is None:
        return None
    h, w = frame.shape[:2]
    scale = w / 1920
    rows = [(round(1777 * scale), h - round(bottom * scale)) for bottom in (770, 664)]
    slots = [read_slot(frame, center) for center in rows]
    if {active, *slots} != set(range(1, len(_DIGITS) + 1)):
        return None
    return active, dict(zip(slots, rows, strict=True))


def reserve_portrait(frame, center):
    x, y = center
    radius = round(28 * frame.shape[1] / 1920)
    return cv2.resize(
        frame[y - radius : y + radius, x - radius : x + radius, :3], (56, 56), interpolation=cv2.INTER_AREA
    )


_CENTERS = {"q": (1456, 478), "r": (1352, 204)}
_ANGLES = np.arange(64) * np.pi / 32
_RING = np.arange(53, 59)[:, None]
_YY = np.rint(66 + _RING * np.sin(_ANGLES)).astype(int)
_XX = np.rint(66 + _RING * np.cos(_ANGLES)).astype(int)


def charged(frame, key):
    x, bottom = _CENTERS[key]
    h, w = frame.shape[:2]
    scale = w / 1920
    cx, cy, size = round(x * scale), h - round(bottom * scale), round(66 * scale)
    if size < 1 or cx - size < 0 or cy - size < 0 or cy + size > h or cx + size > w:
        return False
    tile = cv2.resize(frame[cy - size : cy + size, cx - size : cx + size, :3], (132, 132), interpolation=cv2.INTER_AREA)
    b, g, r = cv2.split(tile[_YY, _XX])
    bright = (b > 190) & (g > 175) & (r > 156) & (b >= r)
    return np.count_nonzero(bright.sum(axis=1) >= 47) >= 2
