"""PlayCover route integration with fake windows, clocks and PID events."""

import plistlib
import tempfile
import threading
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from ok.util.os_support import IS_MACOS


@unittest.skipUnless(IS_MACOS, "macOS desktop")
class MacRouteTest(unittest.TestCase):
    def setUp(self):
        from ok.device.macos import Window, bind, discover, resolve_target

        from src.config import config
        from src.route.navigation import RouteNavigationMixin

        self.spec = resolve_target(config)
        self.assertEqual(self.spec["input_mode"], "auto")
        self.api = Mock()
        self.api.titled_content_height.return_value = 450
        self.window = Window(1, 22, "demo.app", "AzurPromilia", "AzurPromilia", "Test", (0, 0, 800, 478))
        self.api.windows.return_value = [self.window]
        self.api.foreground.return_value = False
        self.api.frame.return_value = np.zeros((478, 800, 3), np.uint8)
        self.enterContext(patch("ok.device.macos.native_api", return_value=self.api))
        self.profile = Mock()

        @contextmanager
        def session(path, bundle, reload):
            self.profile.open(path, bundle)
            try:
                yield self.profile.verify
            finally:
                self.profile.close()

        self.enterContext(patch("ok.device.macos.mapping_session", session))
        self.capture, self.device = bind(discover(self.spec)["mac_1"], self.spec, threading.Event())
        self.assertEqual(self.capture.get_frame().shape, (450, 800, 3))
        self.assertEqual(self.capture.get_abs_cords(0, 0), (0, 28))
        self.route = RouteNavigationMixin()
        self.route.hwnd = self.capture
        self.route.paused = False
        self.route.scheduler = Mock()
        self.route.next_frame = Mock()
        self.route.executor = Mock(interaction=self.device, paused=False, exclusive_owner=None, current_job=None)
        self.route.executor.current_task = self.route
        self.enterContext(self.device.input_session(self.route))
        self.addCleanup(self.device.on_destroy)

    def test_original_route_keys_and_turn_without_foreground(self):
        from src.route.navigation import RouteKeys

        self.assertTrue(self.route._can_drive())
        with RouteKeys(self.device, self.route._can_drive) as keys:
            keys.set("w", "d")
        from ok import og

        from src.core.base_mixin.runtime_mixin import RuntimeMixin

        self.route.active_and_send_mouse_delta = RuntimeMixin.active_and_send_mouse_delta.__get__(self.route)
        self.route._child_session_interaction = lambda: None
        self.route.get_game_hwnd = lambda: self.capture.hwnd
        with patch.object(og, "device_manager", Mock(interaction=self.device)):
            self.assertTrue(self.route._route_turn(-50, 0))
        self.assertEqual([c.args[1] for c in self.api.key.call_args_list if c.args[2]], ["w", "d", "left"])
        self.assertEqual(self.profile.open.call_count, 1)
        self.api.mouse.assert_not_called()
        self.api.activate.assert_not_called()

    def test_attack_hold_lock_skills_jump_and_slots(self):
        from src.image.team_portraits import SLOT_COUNT

        self.device.click(key="middle", name="acquire target", down_time=0)
        self.device.click(down_time=0)
        self.device.mouse_down(key="left")
        self.device.mouse_up(key="left")
        slots = [str(i + 1) for i in range(SLOT_COUNT)]
        for key in ["e", "q", "r", "space", *slots]:
            self.device.send_key(key, 0)
        self.assertEqual(
            [c.args for c in self.api.key.call_args_list],
            [(22, k, down) for k in ["f6", "f7", "f7", "e", "f8", "f9", "space", *slots] for down in (True, False)],
        )
        self.api.mouse.assert_not_called()

    def test_shiny_stops_foreground_wait(self):
        from src.route.shiny_alert import ShinyAlert

        self.route.next_frame.side_effect = ShinyAlert("stop", None, notification_frame=None)
        with self.assertRaises(ShinyAlert):
            self.device.send_key("m")
        self.api.mouse.assert_not_called()
        self.api.key.assert_not_called()
        self.api.activate.assert_not_called()

    def test_profile_button_in_foreground_and_no_implicit_activation(self):
        self.assertFalse(self.capture.bring_to_front())
        self.api.activate.assert_not_called()
        self.api.foreground.return_value = True
        self.device.click(down_time=0)
        self.assertEqual([c.args[0] for c in self.api.mouse.call_args_list], ["down", "up"])
        self.profile.open.assert_not_called()
        self.api.key.assert_not_called()


@unittest.skipUnless(IS_MACOS, "macOS desktop")
class ProfileRoundtripTest(unittest.TestCase):
    def test_shiny_during_temporary_profile_restores_file_and_releases_before_reload(self):
        from ok.device.macos import Window, bind, discover, resolve_target
        from ok.device.playcover import mapping_session
        from ok.task.TaskExecutor import TaskExecutor

        from src.config import config
        from src.route.shiny_alert import ShinyAlert

        spec = resolve_target(config)
        template = spec["profile"].read_bytes()
        data = plistlib.loads(template)
        api = Mock()
        api.windows.return_value = [
            Window(8, 32, data["bundleIdentifier"], "Demo", "AzurPromilia", "", (0, 0, 800, 450))
        ]
        api.foreground.return_value = False
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            keymap = root / "default.plist"
            ref = {"relative": keymap.as_uri()}
            (root / ".config.plist").write_bytes(plistlib.dumps({"defaultKm": ref, "keymapOrder": [ref]}))
            empty = plistlib.dumps(dict(data, buttonModels=[], joystickModel=[]), fmt=plistlib.FMT_BINARY)
            keymap.write_bytes(empty)
            with patch("ok.device.macos.native_api", return_value=api):
                _, device = bind(discover(spec)["mac_8"], spec, threading.Event())
            executor = Mock(interaction=device, paused=False)
            task = Mock(executor=executor, paused=False)
            task.next_frame.side_effect = ShinyAlert("stop", None, notification_frame=None)

            def run():
                device.send_key_down("w")
                self.assertEqual(keymap.read_bytes(), template)
                device.move_relative(50, 0)

            task.run.side_effect = run
            with (
                patch("ok.device.macos.mapping_session", side_effect=lambda *args: mapping_session(*args, folder=root)),
                patch("ok.device.macos.time.sleep"),
                self.assertRaises(ShinyAlert),
            ):
                TaskExecutor._run_with_input(executor, task)
            self.assertFalse(device.has_held_inputs)
            self.assertEqual(keymap.read_bytes(), empty)
            self.assertEqual(
                [c.args for c in api.key.call_args_list],
                [
                    (32, "]", True),
                    (32, "]", False),
                    (32, "w", True),
                    (32, "right", True),
                    (32, "right", False),
                    (32, "w", False),
                    (32, "]", True),
                    (32, "]", False),
                ],
            )
            self.assertEqual(api.key.call_args_list[0].kwargs["held"], {"cmd"})
            api.mouse.assert_not_called()
            api.activate.assert_not_called()
