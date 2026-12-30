"""PlayCover menu controls from mac-ap/tasks/daily.py."""

import math
import re
from functools import partial
from pathlib import Path

import cv2

from src.data.page import (
    page_active,
    page_big_month_card,
    page_commission,
    page_home,
    page_home_buildings,
    page_home_farm_hut,
    page_home_order,
    page_home_seed_storage,
    page_mail,
    page_main,
    page_menu,
    page_shop,
)
from src.image.playcover_minimap import _scaled
from src.image.team_portraits import valid_frame

_ICONS = {
    "open": (0, 0.005, 0.09, 0.139),
    "close": (0.91, 0.003, 0.997, 0.116),
    "mail": (0.13, 0.076, 0.24, 0.21),
    "activity": (0.795, 0.003, 0.88, 0.097),
    "pass": (0.715, 0.003, 0.79, 0.097),
    "home": (0.235, 0.80, 0.35, 0.965),
    "commission": (0.685, 0.653, 0.89, 0.862),
}

# Banners vary by event. Restrict text matching to the respective menu card.
_LABELS = {
    "shop": ((0.58, 0.68, 0.74, 0.80), re.compile(r"^商城$")),
    "commission": ((0.76, 0.68, 0.92, 0.80), re.compile(r"^委[托託]$")),
}


def _icon(frame, name):
    h, w = frame.shape[:2]
    x, y, x2, y2 = _ICONS[name]
    left, top = int(x * w), int(y * h)
    crop = frame[top : int(y2 * h), left : int(x2 * w), :3]
    for variant in ("close", "close_light") if name == "close" else (name,):
        icon = _scaled(Path(f"assets/playcover/daily_{variant}.png"), w / 3456)
        height, width = icon.shape[:2]
        if height > crop.shape[0] or width > crop.shape[1]:
            continue
        _, score, _, (px, py) = cv2.minMaxLoc(cv2.matchTemplate(crop, icon, cv2.TM_CCOEFF_NORMED))
        if score >= (0.85 if variant == "close_light" else 0.80):
            return left + px + width // 2, top + py + height // 2
    return None


def menu_visible(frame):
    return valid_frame(frame) and all(_icon(frame, key) for key in ("mail", "activity", "close"))


def _target(task, frame, name):
    if not valid_frame(frame) or task.is_loading_screen(frame):
        return None
    if name == "open":
        return _icon(frame, name) if task._ui_page_appear_in_frame(page_main, frame) else None
    if not menu_visible(frame):
        return None
    if name in _ICONS and (point := _icon(frame, name)):
        return point
    if name in _LABELS:
        bounds, label = _LABELS[name]
        boxes = task.ocr(box=task.box_of_screen(*bounds), frame=frame, match=label)
        if len(boxes) == 1:
            return boxes[0].center()
    return None


def _tap(name, task):
    previous = None
    for frame in task.loop(2.8):
        point = _target(task, frame, name)
        if previous and point and math.dist(previous, point) < 5:
            task.click(*point)
            return
        previous = point
        task.sleep(0.2)


def navigation_links():
    """Override only the outgoing menu edges, preserving the original graph and back actions."""
    main, menu = page_main.links.copy(), page_menu.links.copy()
    main[page_menu] = partial(_tap, "open")
    for page, name in (
        (page_mail, "mail"),
        (page_home, "home"),
        (page_commission, "commission"),
        (page_active, "activity"),
        (page_big_month_card, "pass"),
        (page_shop, "shop"),
    ):
        main.pop(page, None)
        menu[page] = partial(_tap, name)
    home = page_home.links.copy()
    home[page_home_buildings] = _open_buildings
    home[page_home_order] = _open_orders
    home[page_home_farm_hut] = _open_hut
    farm = page_home_farm_hut.links.copy()
    farm[page_home_seed_storage] = _open_seed_storage
    return {page_main: main, page_menu: menu, page_home: home, page_home_farm_hut: farm}


def _open_hut(task):
    frame = task.next_frame()
    if task._ui_page_appear_in_frame(page_home, frame):
        task.click(task.box_of_screen(0.577, 0.85, 0.600, 0.878))


def _open_seed_storage(task):
    frame = task.next_frame()
    if target := task.find_one("home_seed_manage", frame=frame, threshold=0.6):
        task.click(target)


def _open_buildings(task):
    frame = task.next_frame()
    if task._ui_page_appear_in_frame(page_home, frame) and (target := task.find_one("home_building_manage", frame=frame)):
        task.click(target)


def _open_orders(task):
    frame = task.next_frame()
    if task._ui_page_appear_in_frame(page_home, frame):
        task.click(task.box_of_screen(0.742, 0.85, 0.764, 0.878))
