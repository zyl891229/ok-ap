import unittest
from unittest.mock import Mock

import cv2
import numpy as np
from ok.util.os_support import IS_MACOS

from src.home.inventory import HomeInventory
from src.home.reading import HomeReadError
from src.image.home_inventory import (
    active_equip_tab,
    active_tab,
    backpack_visible,
    equip_rows,
    equip_scroll_ticks,
    grid,
    inventory_click_position,
    inventory_frame,
    particle_frame,
    particle_slots,
)
from tests.test_home_fixtures import fixture_frame


def mobile_bag(x=854, y=226):
    ref = np.zeros((1080, 1920, 3), np.uint8)
    ref[y - 12 : y + 12, 83:107] = 245
    ref[150:174, x - 12 : x + 12] = 245
    # Project eight columns of the upstream inventory fixture at PlayCover scale.
    desktop = fixture_frame("inventory.jpg", 167, 160)
    ref[200:1010, 160:1350] = cv2.resize(desktop[227:875, 255:1207], (1190, 810))
    return ref


@unittest.skipUnless(IS_MACOS, "PlayCover")
class TestMobileInventory(unittest.TestCase):
    def test_mapped_scroll_keeps_the_full_displacement_for_the_driver(self):
        task = Mock()
        task.executor.interaction.mapped_pointer_enabled = True
        HomeInventory(task)._scroll_page(9, after_sleep=0)
        self.assertEqual(task.scroll_relative.call_args.args, (0.42, 0.65, -9))
        self.assertEqual(task.scroll_relative.call_args.kwargs["step"], 0)

    def test_grid_reuses_catalog_and_scroll_decision(self):
        frame = mobile_bag()
        self.assertTrue(backpack_visible(frame))
        self.assertEqual(active_tab(frame), 33)
        task = Mock()
        task.loop.return_value = [frame, frame]
        task.active_time.side_effect = [0.0, 0.25]
        image = HomeInventory(task)._tab_frame(33)
        cells, ticks = grid(image, 33)
        self.assertEqual([c.items[0] for c in cells[:5]], [300001, 300000, 317001, 301001, 301000])
        self.assertEqual(len(cells), 32)
        x, y = inventory_click_position(image, cells[0])
        self.assertAlmostEqual(x * 1920, 232, delta=1)
        self.assertAlmostEqual(y * 1080, 271, delta=1)
        self.assertGreater(ticks, 0)
        task.click.assert_not_called()

    def test_switch_retries_only_on_recognized_backpack(self):
        source, target = mobile_bag(457), mobile_bag()
        unknown = np.full_like(source, 245)
        task = Mock()
        task.loop.return_value = [source, source, unknown, source, target, target]
        task.active_time.side_effect = [0.0, 0.2, 0.8, 0.9, 1.1, 1.4]
        HomeInventory(task)._tab_frame(33, select=True)
        self.assertEqual(len(task.click.call_args_list), 2)
        for click in task.click.call_args_list:
            x, y = click.args
            self.assertAlmostEqual(x * 1920, 854, delta=12)
            self.assertAlmostEqual(y * 1080, 162, delta=8)

    def test_clamped_full_last_row_and_partly_hidden_next_row(self):
        for shift, more in ((120, False), (126, True)):
            with self.subTest(shift=shift):
                frame = mobile_bag()
                cards = frame[200:864, 160:1350].copy()
                frame[200:1010, 160:1350] = 0
                frame[200 + shift : 864 + shift, 160:1350] = cards
                cells, ticks = grid(inventory_frame(frame), 33)
                self.assertEqual(len(cells), 32)
                self.assertEqual(ticks > 0, more)

    def test_switch_category_and_clip_equipment_above_toolbar(self):
        source = mobile_bag(457, 345)
        target = mobile_bag(358, 463)
        self.assertEqual(active_tab(source), 203)
        self.assertEqual(active_equip_tab(target), 1)
        self.assertIsNone(active_tab(target))
        task = Mock()
        task.loop.return_value = [source, None, target, target]
        task.active_time.side_effect = [0.0, 0.3, 0.6]
        image = HomeInventory(task)._equipment_frame(1, select=True)
        task.click.assert_called_once_with(95 / 1920, 463 / 1080, after_sleep=0.23)
        self.assertEqual(len(equip_rows(image)), 4)
        self.assertGreater(equip_scroll_ticks(image), 0)

    def test_late_popup_cleanup_never_requests_a_foreground_mouse_move(self):
        desktop = fixture_frame("particles_popup.png", 1010, 100)
        popup = cv2.resize(desktop[:864, 384:], (1920, 1080))
        task = Mock()
        bag = mobile_bag()
        task.loop.side_effect = [[bag], [popup, bag]]
        task.active_time.return_value = 1.0
        with self.assertRaises(HomeReadError):
            HomeInventory(task)._read_particles({700}, {})
        task.send_key.assert_called_once_with("esc", after_sleep=0.2)
        task.move_relative.assert_not_called()

    def test_popup_dismissal_requires_recognized_popup(self):
        desktop = fixture_frame("particles_popup.png", 1010, 100)
        popup = cv2.resize(desktop[:864, 384:], (1920, 1080))
        image, mobile = particle_frame(popup)
        self.assertTrue(mobile)
        self.assertEqual([slot.item for slot in particle_slots(image)], list(range(700, 709)))
        unknown = np.zeros_like(popup)
        task = Mock()
        task.loop.return_value = [unknown, popup, popup, unknown, popup, mobile_bag()]
        task.active_time.side_effect = [0.0, 0.1, 0.6]
        HomeInventory(task)._dismiss_particles_popup()
        self.assertEqual(task.send_key.call_count, 2)
        task.send_key.assert_called_with("esc", after_sleep=0.2)
        task.move_relative.assert_not_called()
