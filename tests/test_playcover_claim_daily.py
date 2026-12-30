import unittest
from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np
from ok.util.os_support import IS_MACOS

from src.data.page import page_active, page_big_month_card
from src.interaction.desktop import GameInteraction
from tests import test_claim_mail
from tests.test_claim_shop import BROWN, YELLOW, draw_button


def centered_panel(frame):
    h, w = frame.shape[:2]
    return cv2.warpAffine(frame, cv2.getRotationMatrix2D((w / 2, h / 2), 0, 1.25), (w, h))


def mobile_frame(*icons):
    frame = np.zeros((1080, 1920, 3), np.uint8)
    for name, x, y, *scale in icons:
        path = next(Path("assets/templates").glob(f"{name}_1920x1080_*.png"))
        factor = scale[0] if scale else 1.25
        icon = cv2.resize(cv2.imread(str(path)), None, fx=factor, fy=factor)
        h, w = icon.shape[:2]
        frame[y : y + h, x : x + w] = icon
    return frame


@unittest.skipUnless(IS_MACOS, "PlayCover")
class TestPlayCoverClaimDaily(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        test_claim_mail.TestClaimMail.setUpClass()
        cls.mail = test_claim_mail.TestClaimMail()

    def replay(self, *frames):
        task = self.mail.replay(*frames)
        task.executor.interaction = Mock(spec=GameInteraction)
        return task

    def test_mobile_empty_mail_is_not_loading(self):
        task = self.replay(centered_panel(self.mail.empty))
        frame = task.next_frame()
        self.assertTrue(task._is_empty_mailbox(frame))
        frame[450:590, 330:760] = 235
        self.assertFalse(task._is_empty_mailbox(frame))

    def test_delete_targets_mobile_footer_only_after_mail_claim(self):
        full = centered_panel(self.mail.full)
        claimed = mobile_frame(("mail_claimed_popup", 902, 146))
        task = self.replay(full, full, claimed, full, full, centered_panel(self.mail.empty))
        task.claim_mail()
        claim, delete = (c.args[0] for c in task.click.call_args_list)
        self.assertEqual(claim.name, "mail_button_claim_all")
        self.assertLess(delete.center()[0], 400)
        self.assertGreater(delete.center()[1], 880)

    def test_mobile_reward_popup_uses_original_visibility_threshold(self):
        frame = np.zeros((1108, 1971, 3), np.uint8)
        frame[378:419, 955:1018] = cv2.imread("tests/fixtures/playcover/claim_popup.png")
        task = self.replay(frame)
        task.executor.method.height, task.executor.method.width = frame.shape[:2]
        self.assertTrue(task.handle_claim_popup(frame))
        frame[378:419, 955:983] = 0
        self.assertFalse(task.handle_claim_popup(frame))
        task.click.assert_called_once()

    def test_mobile_mail_checks_transient_feedback_before_retry(self):
        full = centered_panel(self.mail.full)
        task = self.replay(full, full, mobile_frame(("mail_claimed_popup", 902, 146)), full)
        task.config = {"删除已读邮件": False}
        # Each replay frame costs 250 ms. Keep the original one-second input interval.
        task.claim_mail()
        task.click.assert_called_once()
        task.sleep.assert_called_once_with(0.75)

    def test_keymap_notification_leaves_outer_tab_edges_visible(self):
        daily, weekly = "active_daily_check", "active_weekly_check"
        for tab, other, x, y in ((daily, weekly, 640, 52), (weekly, daily, 1237, 39)):
            frame = mobile_frame(("active_check", 219, 928))
            task = self.replay(frame)
            feature = task.executor.feature_set.get_feature_by_name(frame, tab)
            edge = cv2.flip(feature.mat, 1)
            height, width = edge.shape[:2]
            frame[y : y + height, x : x + width] = edge
            self.assertTrue(task._active_tab_selected(tab, frame))
            self.assertFalse(task._active_tab_selected(other, frame))
            frame[910:] = 0
            self.assertFalse(task._active_tab_selected(tab, frame))

    def test_active_tasks_and_weekly_tab(self):
        active = ("active_check", 219, 928)
        daily = mobile_frame(active, ("active_daily_check", 896, 53))
        claim = mobile_frame(active, ("active_daily_check", 896, 53), ("active_daily_claim_task", 1833, 244))
        weekly = mobile_frame(active, ("active_weekly_check", 981, 39))
        task = self.replay(claim, claim, *([daily] * 6), weekly)
        self.assertTrue(task._ui_page_appear_in_frame(page_active, claim))
        task.claim_active()
        hit, tab = (c.args[0] for c in task.click.call_args_list)
        self.assertEqual(hit.name, "active_daily_claim_task")
        self.assertGreater(tab.center()[0], 1000)

    def test_shop_detail_uses_centered_panel_and_rejects_paid_style(self):
        selected = mobile_frame(
            ("shop_check", 56, 36),
            ("shop_click_1_check", 590, 1017, 1),
            ("shop_limited_tab_icon", 1405, 129, 1),
            ("shop_click_2_check", 1460, 164, 1),
        )
        listing = selected.copy()
        draw_button(listing, (981, 366, 1182, 410), YELLOW, BROWN, 4)
        for paid in (False, True):
            with self.subTest(paid=paid):
                detail = np.zeros_like(selected)
                draw_button(detail, (1015, 678, 1491, 744), BROWN if paid else YELLOW, BROWN, 4)
                task = self.replay(selected, selected, listing, detail, selected)
                task.scroll = Mock()
                task.claim_shop()
                task.scroll.assert_not_called()
                self.assertEqual(task.click.call_count, 1 if paid else 2)
                if not paid:
                    self.assertGreater(task.click.call_args.args[0].center()[1], 700)

    def test_pass_claim_requires_notification_and_button(self):
        tab = ("big_month_card_task_check", 1105, 1022)
        button = ("big_month_card_button_claim_all", 1815, 842)
        mark = ("active_daily_exclamation_mark", 1840, 828)
        claim = mobile_frame(tab, button, mark)
        idle = mobile_frame(tab, button)
        reward = mobile_frame(("big_month_card_reward_check", 694, 1024))
        level_up = mobile_frame(("big_month_card_levelup_popup", 820, 419))
        task = self.replay(claim, claim, level_up, *([idle] * 6), reward)
        self.assertTrue(task._ui_page_appear_in_frame(page_big_month_card, reward))
        task.claim_big_month_card()
        hit, dismiss, next_tab = (c.args[0] for c in task.click.call_args_list)
        self.assertEqual(hit.name, "big_month_card_button_claim_all")
        self.assertEqual(dismiss.center(), task.safe_box.center())
        self.assertLess(next_tab.center()[0], 900)
