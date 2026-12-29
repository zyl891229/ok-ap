"""Offline checks for the selected desktop adapter. No live hooks or window access."""

import threading
import unittest
from unittest.mock import Mock, patch

from ok.util.os_support import IS_MACOS, IS_WINDOWS

from src.interaction.desktop import GameInteraction
from src.interaction.key import restrict_inputs
from src.interaction.key_mapping import key_mapping
from src.interaction.mouse import InputFocusError


@unittest.skipUnless(IS_MACOS or IS_WINDOWS, "native desktop")
class DesktopInteractionTest(unittest.TestCase):
    def test_project_uses_platform_interaction(self):
        from src.config import config

        if IS_WINDOWS:
            from src.interaction.game_interaction import GameInteraction as WindowsInteraction

            self.assertIs(GameInteraction, WindowsInteraction)
        else:
            from ok.device.macos import MacInteraction, resolve_target

            self.assertTrue(issubclass(GameInteraction, MacInteraction))
            self.assertIs(resolve_target(config)["interaction"], GameInteraction)
        self.assertIn(GameInteraction, config["windows"]["interaction"])

    @unittest.skipUnless(IS_MACOS, "macOS input adapter")
    def test_mac_input_respects_mapping_permissions_and_focus(self):
        from ok.device.macos import MacCapture, Window

        window = Window(1, 10, "demo.app", "Demo", "Demo", "", (0, 0, 800, 600))
        api = Mock()
        api.windows.return_value = [window]
        api.foreground.return_value = True
        device = GameInteraction(MacCapture(window, threading.Event(), api))
        with patch.object(key_mapping, "resolve", return_value="f") as resolve, restrict_inputs(frozenset({"e"})):
            with self.assertRaises(PermissionError):
                device.send_key_down("a")
            device.send_key_down("e")
            resolve.assert_called_once_with("e")
            api.foreground.return_value = False
            with self.assertRaises(InputFocusError) as error:
                device.send_key_down("e")
            self.assertFalse(error.exception.activate)
            self.assertEqual(error.exception.hwnd, window.id)
        with restrict_inputs(frozenset()):
            device.release_inputs()
        self.assertEqual([c.args for c in api.key.call_args_list], [(10, "f", True), (10, "f", False)])
        api.mouse.assert_not_called()
        self.assertFalse(device.has_held_inputs)

    @unittest.skipUnless(IS_MACOS, "macOS physical shortcut adapter")
    def test_mac_skill_listener_uses_original_combat_gate(self):
        from src.tasks.trigger.auto_combat_task import _SkillKeyListener

        task = Mock()
        listener = object.__new__(_SkillKeyListener)
        listener.task = task
        task.can_force_combat.return_value = False
        listener._on_key("e", True)
        task.can_force_combat.return_value = True
        listener._on_key("e", False)
        task.mark_skill_key.assert_not_called()
        self.assertFalse(listener._on_key("r", True))
        task.mark_skill_key.assert_called_once_with()
