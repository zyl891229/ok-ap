import unittest
from unittest.mock import Mock

import cv2
import numpy as np

from src.data.page import (
    Page,
    page_commission,
    page_home,
    page_home_buildings,
    page_mail,
    page_main,
    page_menu,
    page_shop,
)
from src.image.playcover_menu import menu_visible, navigation_links


class PlayCoverMenuTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(Page.clear_connection)
        self.frame = np.zeros((1080, 1920, 3), np.uint8)
        for name, x, y in (("mail", 350, 160), ("activity", 1600, 58), ("close", 1858, 58), ("home", 556, 965)):
            icon = cv2.imread(f"assets/playcover/daily_{name}.png")
            icon = cv2.resize(icon, None, fx=1920 / 3456, fy=1920 / 3456, interpolation=cv2.INTER_AREA)
            h, w = icon.shape[:2]
            self.frame[y - h // 2 : y - h // 2 + h, x - w // 2 : x - w // 2 + w] = icon

    def test_building_entry_requires_visible_home_and_icon(self):
        task = Mock()
        action = navigation_links()[page_home][page_home_buildings]
        task._ui_page_appear_in_frame.return_value = False
        action(task)
        task.find_one.assert_not_called()
        task._ui_page_appear_in_frame.return_value = True
        task.find_one.return_value = None
        action(task)
        task.click.assert_not_called()
        task.find_one.return_value = target = Mock()
        action(task)
        task.click.assert_called_once_with(target)

    def test_shortcuts_route_through_menu_only_for_playcover(self):
        for destination in (page_shop, page_commission):
            Page.init_connection(destination, navigation_links())
            self.assertIs(page_main.parent, page_menu)
            self.assertIs(page_menu.parent, destination)
            Page.init_connection(destination)
            self.assertIs(page_main.parent, destination)

    def test_menu_requires_three_markers_and_stable_target(self):
        task = Mock()
        task.is_loading_screen.return_value = False
        task.loop.return_value = [self.frame, self.frame.copy()]
        self.assertTrue(menu_visible(self.frame))
        navigation_links()[page_menu][page_home](task)
        task.click.assert_called_once_with(556, 965)
        task.click.reset_mock()
        partial = self.frame.copy()
        partial[:, 1730:] = 0
        self.assertFalse(menu_visible(partial))
        task.loop.return_value = [self.frame, partial, self.frame]
        navigation_links()[page_menu][page_mail](task)
        task.click.assert_not_called()

    def test_ambiguous_shop_does_not_click(self):
        task = Mock()
        task.is_loading_screen.return_value = False
        task.loop.return_value = [self.frame, self.frame.copy()]
        task.ocr.return_value = [Mock(), Mock()]
        navigation_links()[page_menu][page_shop](task)
        task.click.assert_not_called()
