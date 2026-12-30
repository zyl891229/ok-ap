"""Mobile minimap geometry from mac-ap/core/navigation.py."""

import math
import time
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from src.image.team_portraits import valid_frame

# Offsets are measured at each desktop template's source resolution.
_MOBILE_FEATURES = {
    "dialog_remember_check": (-36, 1, 1.25),
    "dialog_remember_uncheck": (-36, 1, 1.25),
    "char_button": (-30, 24, 1.56),
    "mail_all_icon": (-168, -72, 1.25),
    "mail_button_claim_all": (-83, 67, 1.25),
    "mail_claimed_popup": (-12, 42, 1.25),
    "claim_popup": (-6, -34, 1.25),
    "active_check": (-28, -33, 1.25),
    "active_daily_check": (-13, 11, 1.25),
    "active_weekly_check": (4, 8, 1.25),
    "active_daily_exclamation_mark": (-8, 7, 1.25),
    "active_weekly_exclamation_mark": (58, 7, 1.25),
    "active_daily_claim_task": (80, 54, 1.25),
    "active_weekly_claim_task": (80, 54, 1.25),
    "big_month_card_check": (3, -51, 1.25),
    "big_month_card_task_check": (29, -11, 1.25),
    "big_month_card_reward_check": (-53, -11, 1.25),
    "big_month_card_button_claim_all": (-22, -1, 1.25),
    "big_month_card_levelup_popup": (-28, -24, 1.25),
    "shop_check": (11, 7, 1.25),
    "commission_check": (27, -57, 1.25),
    "commission_daily_material_check": (-95, -36, 1.25),
    "home_seed_manage": (155, -11, 1.25),
    "home_seed_storage": (83, -126, 1.25),
    "home_kibo_manage": (-36, -34, 1.25),
    "home_building_manage": (6, -106, 1.25),
    "home_building_claim": (94, -89, 1.25),
    "home_ranch_claim": (-66, -54, 1.25),
    "home_claim_cross": (-12, -72, 1.25),
    "home_levelup_popup": (-104, 20, 1.25),
    "home_order_sell": (13, -43, 1.25),
    "home_building_check": (-18, 10, 1.25),
    "home_production_queue": (47, 14, 1.0),
    "home_hatch_result": (-122, 25, 1.25),
}


def has_mobile_layout(name):
    return isinstance(name, str) and name in _MOBILE_FEATURES


def adjust_mobile_feature(name, feature):
    if name not in _MOBILE_FEATURES:
        return
    dx, dy, scale = _MOBILE_FEATURES[name]
    feature.desktop_reference = (feature.x, feature.y, feature.mat)
    feature.x += round(dx * feature.scaling)
    feature.y += round(dy * feature.scaling)
    feature.mat = cv2.resize(feature.mat, None, fx=scale, fy=scale)
    if name == "claim_popup":
        # Exclude the translucent backdrop. Keep the same three bright diamonds and 0.97 threshold.
        feature.mask = cv2.inRange(cv2.cvtColor(feature.mat, cv2.COLOR_BGR2GRAY), 195, 255)
    feature.template_cache.clear()


@lru_cache(maxsize=32)
def _scaled(path, scale):
    image = cv2.imread(str(path))
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def riding_state(frame):
    """Use the mobile control layouts from mac-ap/tasks/travel.py and tasks/combat.py."""
    if not valid_frame(frame):
        return None
    folder = Path("assets/playcover")
    h, w = frame.shape[:2]

    def score(path, reference_width, bounds):
        x, y, x2, y2 = bounds
        crop = frame[int(y * h) : int(y2 * h), int(x * w) : int(x2 * w), :3]
        icon = _scaled(path, w / reference_width)
        if any(a < b for a, b in zip(crop.shape[:2], icon.shape[:2], strict=True)):
            return 0
        return cv2.minMaxLoc(cv2.matchTemplate(crop, icon, cv2.TM_CCOEFF_NORMED))[1]

    wings = (
        score(folder / "ap_ascend.png", 2232, (0.72, 0.46, 0.94, 0.75)),
        score(folder / "ap_descend.png", 2232, (0.79, 0.56, 1, 0.84)),
    )
    if min(wings) >= 0.79 or (max(wings) > 0.57 and score(folder / "ap_fly.png", 3456, (0, 0.66, 0.115, 0.94)) >= 0.86):
        return True
    attacks = [(path, 3456) for path in folder.glob("*_attack.png")]
    attacks.append((folder / "ap_fan.png", 2232))
    if any(score(p, width, (0.74, 0.65, 0.87, 0.84)) >= 0.84 for p, width in attacks):
        return False
    return None


@dataclass(frozen=True)
class Arrow:
    x: float
    y: float
    radius: float
    heading: float
    score: float


@lru_cache(maxsize=1)
def _arrows():
    angle = np.deg2rad(np.arange(0, 360, 2))[:, None, None]
    y, x = np.mgrid[-15:16, -15:16]
    along = x * np.sin(angle) - y * np.cos(angle)
    across = abs(x * np.cos(angle) + y * np.sin(angle))
    return (along <= 11.8 - 2.12 * across) & (along >= -1.9 - 0.80 * across)


def read_arrow(frame):
    if frame is None or not frame.size:
        return None
    h, w = frame.shape[:2]
    left, top = round(0.088 * w), round(0.045 * h)
    crop = frame[top : round(0.27 * h), left : round(0.12 * w)]
    if min(crop.shape[:2]) < 4:
        return None
    ink = cv2.inRange(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV), (8, 76, 203), (29, 255, 255))
    n, ids, stats, centers = cv2.connectedComponentsWithStats(ink)
    found = []
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        cx, cy = centers[i]
        if abs((cx + left) / w - 0.104) > 0.003 or not 75 < area * (2660 / w) ** 2 < 255:
            continue
        # Compare at a fixed area around the ink centroid, independent of DPI.
        scale = math.sqrt(area / 168)
        transform = np.float32([[scale, 0, cx - 15 * scale], [0, scale, cy - 15 * scale]])
        patch = cv2.warpAffine(
            (ids == i).astype("uint8"), transform, (31, 31), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP
        )
        shapes = _arrows()
        overlap = (shapes & patch).sum(axis=(1, 2))
        scores = overlap / (shapes.sum(axis=(1, 2)) + patch.sum() - overlap)
        best = int(scores.argmax())
        if scores[best] < 0.62 or scores[best] - np.roll(scores, -best)[24:-23].max() < 0.09:
            continue
        found.append(Arrow(0.104 * w, float(cy + top), 0.060 * w, best * 2.0, float(scores[best])))
    return found[0] if len(found) == 1 else None


Y, X = np.mgrid[-68:69, -68:69].astype("f")


def minimap(frame, arrow):
    return cv2.remap(frame, arrow.x + X * (arrow.radius / 68), arrow.y + Y * (arrow.radius / 68), cv2.INTER_LINEAR)


def rotation_heading(before, after, expected):
    """Estimate yaw from moving cone edges on a stationary, north-locked tile.

    When the view turns clockwise the clockwise edge brightens and the
    counterclockwise edge dims. Fixed terrain and symbols cancel out.
    """
    if not 9 <= abs(expected) <= 85 or before is None or after is None:
        return None
    angles = np.deg2rad(np.arange(360, dtype="f"))[:, None]
    r = np.arange(9, 43, dtype="f")
    diff = cv2.remap(after.astype("f") - before, 68 + r * np.sin(angles), 68 - r * np.cos(angles), cv2.INTER_LINEAR)
    profile = np.median(diff, axis=(1, 2))
    # The two changed sectors are centred 98 degrees apart.
    contrast = np.sign(expected) * (np.roll(profile, -49) - np.roll(profile, 49))
    half = round(abs(expected) / 2)
    blurred = np.convolve(np.pad(contrast, half, mode="wrap"), np.ones(2 * half + 1) / (2 * half + 1), mode="valid")
    i = int(blurred.argmax())
    others = np.roll(blurred, -i)[18:-17]
    if blurred[i] < 10 or blurred[i] - others.max() < 3:
        return None
    return (i + expected / 2) % 360


_last_tile = ContextVar("last_minimap_tile", default=None)
_turn_reference = ContextVar("minimap_turn_reference", default=None)


def record_camera_turn(expected):
    """Bind a delivered, stationary joystick pulse to the preceding camera observation."""
    previous = _last_tile.get()
    _last_tile.set(None)
    _turn_reference.set(None)
    if previous is not None and expected and time.monotonic() - previous[0] < 2.4:
        _turn_reference.set((time.monotonic(), previous[1], expected))


def observed_heading(tile):
    now = time.monotonic()
    _last_tile.set((now, tile))
    heading = camera_heading(tile)
    reference = _turn_reference.get()
    if heading is None and reference is not None and now - reference[0] < 2.4:
        _, before, expected = reference
        heading = rotation_heading(before, tile, expected)
    return heading


def camera_heading(tile):
    gray = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY)
    angles = np.deg2rad(np.arange(360, dtype="f"))[:, None]
    radius = np.arange(12, 57, dtype="f")
    polar = cv2.remap(gray, 68 + radius * np.sin(angles), 68 - radius * np.cos(angles), cv2.INTER_LINEAR).astype("f")
    # Require agreement near the arrow and across the full cone. A road
    # cutting the outer annulus otherwise produces a stable false direction.
    votes = []
    for gap in (2, 3, 4):
        diff = np.roll(polar, -gap, 0) - np.roll(polar, gap, 0)
        for length in (24, 45):
            edge = np.median(diff[:, :length], axis=1)
            votes.append(np.minimum(np.roll(edge, 49), -np.roll(edge, -49)))
    # A road intersection in the outer ring can masquerade as a cone.
    # Require support from a region close to the arrow as a tie breaker.
    inner_r = np.arange(7, 17, dtype="f")
    inner = cv2.remap(gray, 68 + inner_r * np.sin(angles), 68 - inner_r * np.cos(angles), cv2.INTER_LINEAR).astype("f")
    inner_edge = np.median(np.roll(inner, -4, 0) - np.roll(inner, 4, 0), axis=1)
    near = np.minimum(np.roll(inner_edge, 49), -np.roll(inner_edge, -49))
    # Shoreline contrast can be much stronger than the translucent cone.
    # Clip it and discount peaks without support along the longer rays.
    long_edge = np.mean(votes[1::2], axis=0)
    scores = 0.56 * np.mean(np.clip(votes, -12, 23), axis=0) + 0.44 * np.clip(near, -12, 22)
    scores -= np.maximum(0, 9 - long_edge)
    i = int(scores.argmax())
    if scores[i] >= 8 and scores[i] - np.roll(scores, -i)[14:-13].max() >= 4:
        return float(i)
    # Pale yellow shorelines can wash out the grey cone while the blue
    # channel still shows a clear pair of edges. Clip strong map icons.
    blue = cv2.remap(
        tile[:, :, 0], 68 + radius * np.sin(angles), 68 - radius * np.cos(angles), cv2.INTER_LINEAR
    ).astype("f")[:, :29]
    diff = np.roll(blue, -3, 0) - np.roll(blue, 3, 0)
    edge = np.clip(diff, -23, 23).mean(axis=1)
    left, right = np.roll(edge, 49), -np.roll(edge, -49)
    combined = left + right
    i = int(combined.argmax())
    if min(left[i], right[i]) >= 7 and combined[i] >= 20 and combined[i] - np.roll(combined, -i)[14:-13].max() >= 6:
        return float(i)
    return None
