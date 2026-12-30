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
    def test_mobile_team_requires_distinct_slots_and_full_skill_ring(self):
        import cv2

        from src.combat.team_manager import TeamManager
        from src.image.combat_hud import skill_ready
        from src.image.playcover_party import _DIGITS, party_slots
        from src.route.navigation import party_and_minimap_visible

        frame = np.zeros((1080, 1920, 3), np.uint8)

        def draw(x, y, number):
            digit = _DIGITS[number - 1]
            h, w = digit.shape
            frame[y - h // 2 : y - h // 2 + h, x - w // 2 : x - w // 2 + w] = digit[:, :, None] * 255

        draw(1159, 985, 2)
        draw(1845, 291, 1)
        draw(1845, 397, 3)
        self.assertEqual(TeamManager.team_state(frame), (True, 1, 3))
        self.assertFalse(party_and_minimap_visible(frame))
        with patch("src.route.navigation.minimap_heading", return_value=0):
            self.assertTrue(party_and_minimap_visible(frame))
        self.assertFalse(skill_ready(frame, "q"))
        cv2.circle(frame, (1456, 602), 56, (255, 255, 255), 6)
        self.assertTrue(skill_ready(frame, "q"))
        self.assertFalse(skill_ready(frame, "r"))
        draw(1845, 397, 1)
        self.assertIsNone(party_slots(frame))
        with patch("src.route.navigation.minimap_heading", return_value=0):
            self.assertFalse(party_and_minimap_visible(frame))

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
        self.api.window_stream.return_value.read.return_value = np.zeros((478, 800, 3), np.uint8)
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

    def test_long_ground_leg_moves_relative_to_camera_and_releases_before_arrival(self):
        from src.route.store import RoutePose

        locator = Mock(position=(0, 0))
        locator.area.projection.rotation_deg = 0
        positions = [0, 5, 10, 15, 18.5, 19.7, 20, 20]
        locator.locate.side_effect = [(x, 0) for x in positions]
        keys = Mock(interaction=self.device)
        self.route.loop = Mock(return_value=range(len(positions)))
        self.route.active_time = Mock(side_effect=range(20))
        self.route._route_turn = Mock()
        self.route.sleep = Mock()
        self.route.has_target_lock = Mock(return_value=False)
        with patch("src.route.navigation.minimap_heading", return_value=90):
            self.route._follow_line(locator, [RoutePose((0, 0), False), RoutePose((20, 0), False)], keys)
        self.assertEqual(keys.set.call_args_list[0].args, ("w",))
        for press, release in zip(keys.set.call_args_list[::2], keys.set.call_args_list[1::2], strict=True):
            self.assertLessEqual(press.kwargs["max_hold"], 0.65)
            self.assertEqual(release.args, ())
        self.assertEqual(self.route.sleep.call_args_list[1].args, (self.device.movement_settle_seconds,))
        self.route._route_turn.assert_not_called()

    def test_quantity_keys_stop_before_background_slot_switch(self):
        from src.interaction.mouse import InputFocusError

        self.api.foreground.return_value = True
        with (
            self.assertRaises(InputFocusError),
            self.device.foreground_text_keys(),
            patch.object(self.device, "resolve_key", return_value="q"),
        ):
            self.device.send_key("2", 0)
            self.api.foreground.return_value = False
            self.device.send_key("1", 0)
        self.assertEqual([call.args for call in self.api.key.call_args_list], [(22, "2", True), (22, "2", False)])
        self.api.mouse.assert_not_called()

    def test_daily_and_home_use_mapped_clicks_in_one_time_sessions(self):
        from src.tasks.onetime.daily_task import DailyTask
        from src.tasks.onetime.home_daily_task import HomeDailyTask

        for task_type in (DailyTask, HomeDailyTask):
            task = Mock(spec=task_type, paused=False)
            device = type(self.device)(self.capture, mode="auto", profile=self.spec["profile"])
            task.executor = Mock(interaction=device, paused=False)
            with (
                device.input_session(task),
                patch("ok.device.macos.mapped_button") as binding,
                patch.object(device, "foreground_only", side_effect=AssertionError("unexpected foreground dependency")),
            ):
                device.click(400, 225)
                self.assertTrue(device.mapped_pointer_enabled)
                binding.assert_called_once()
            self.assertFalse(device.mapped_pointer_enabled)
        self.api.mouse.assert_not_called()

    def test_teleport_routes_keys_pan_and_click_only_inside_map(self):
        from src.core.base_mixin.map_mixin import MapMixin
        from src.route.shiny_alert import ShinyAlert

        task = Mock(executor=self.route.executor, hwnd=self.capture)
        point = Mock(spawn_xz=(0, 0))
        area = Mock()
        area.waypoint.return_value = point

        def open_map(area_id):
            self.device.send_key("m", 0)
            MapMixin._pan_map(task, 800, 450, 200, 30)
            self.device.click(100, 90)
            self.device.send_key("esc", 0)
            raise ShinyAlert("stop", None, notification_frame=None)

        task.open_region_map.side_effect = open_map
        with (
            patch("src.core.base_mixin.map_mixin.map_catalog", return_value={1: area}),
            patch("ok.device.macos.mapped_button") as binding,
            patch.object(self.device, "_wait", return_value=True),
            self.assertRaises(ShinyAlert),
        ):
            MapMixin.teleport_to(task, 1, 2)
        self.assertEqual(binding.call_args.args[2:5], ("f6", 0.125, 0.2))
        self.assertEqual([c.args[1] for c in self.api.key.call_args_list if c.args[2]], ["m", "right", "f6", "esc"])
        self.assertFalse(self.device.mapped_pointer_enabled)
        self.assertFalse(self.device.has_held_inputs)
        self.api.mouse.assert_not_called()
        self.api.activate.assert_not_called()

    def test_mobile_walk_turns_before_moving_and_checks_another_frame(self):
        from src.route.store import RoutePose

        locator = Mock(position=(0, 0))
        locator.area.projection.rotation_deg = 0
        locator.locate.side_effect = [(0, 0), (0, 0), (20, 0)]
        keys = Mock(interaction=self.device)
        self.route.loop = Mock(return_value=[0, 1, 2])
        self.route.active_time = Mock(side_effect=range(20))
        self.route._route_turn = Mock()
        self.route.sleep = Mock()
        self.route.has_target_lock = Mock(return_value=False)
        with patch("src.route.navigation.minimap_heading", side_effect=lambda f, **kw: (60, 90, 90)[f]):
            self.route._follow_line(locator, [RoutePose((0, 0), False), RoutePose((20, 0), False)], keys)
        self.route._route_turn.assert_called_once()
        self.assertEqual([c.args for c in keys.set.call_args_list if c.args], [("w",)])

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

    def test_uncertain_mobile_heading_uses_original_detector_on_registered_tile(self):
        from src.image.route_navigation import minimap_heading

        y, x = np.mgrid[-68:69, -68:69]
        cone = np.abs(np.degrees(np.arctan2(x, -y))) < 49
        tile = np.repeat((cone.astype(np.uint8) * 128)[:, :, None], 3, axis=2)
        frame = np.zeros((540, 960, 3), np.uint8)
        with (
            patch("src.image.route_navigation.read_arrow", return_value=object()),
            patch("src.image.route_navigation.minimap", return_value=tile),
            patch("src.image.route_navigation.observed_heading", return_value=None),
        ):
            self.assertEqual(minimap_heading(frame, camera=True), 0)
            tile[:] = 0
            self.assertIsNone(minimap_heading(frame, camera=True))

    def test_missing_heading_uses_only_recent_measured_motion(self):
        from contextvars import Context

        from src.image.playcover_minimap import observed_heading, record_camera_turn

        context = Context()
        before, after = object(), object()
        with (
            patch("src.image.playcover_minimap.camera_heading", side_effect=[287, None, None, 315, None]),
            patch("src.image.playcover_minimap.rotation_heading", return_value=261) as measure,
            patch("src.image.playcover_minimap.time.monotonic", return_value=1.0) as clock,
        ):
            self.assertEqual(context.run(observed_heading, before), 287)
            context.run(record_camera_turn, -26)
            self.assertEqual(context.run(observed_heading, after), 261)
            measure.assert_called_once_with(before, after, -26)
            self.assertIsNone(observed_heading(after))
            self.assertEqual(context.run(observed_heading, after), 315)
            clock.return_value = 10
            self.assertIsNone(context.run(observed_heading, after))
            self.assertEqual(measure.call_count, 1)

    def test_mobile_detour_checks_each_pulse_and_changes_side_after_a_wedge(self):
        from unittest.mock import call

        self.route._pulse = Mock()
        locator = Mock()
        locator.area.projection.rotation_deg = 0
        self.route._resting_position = Mock(side_effect=[(0, 0), (0.1, 0), (0, -4), (5, -4), (5, 1)])
        with patch("src.route.navigation.minimap_heading", return_value=90):
            self.route._step_around_obstacle(locator, 0, (0, 15))
        self.assertEqual(
            self.route._pulse.call_args_list,
            [call(("a",), 1.1), call(("s",), 1.05), call(("d",), 1.25), call(("a",), 0.95)],
        )
        self.route._pulse.reset_mock()
        self.route._resting_position.side_effect = [(0, 0), (0, -4), (6, -4)]
        self.route._step_around_obstacle(locator, 1, (7, -4))
        self.assertEqual(self.route._pulse.call_args_list, [call(("s",), 0.85), call(("d",), 1.55)])

    def test_mobile_detour_stops_on_shiny_before_another_key(self):
        from src.route.shiny_alert import ShinyAlert

        self.route._pulse = Mock()
        self.route._resting_position = Mock(side_effect=[(0, 0), ShinyAlert("stop", None, notification_frame=None)])
        with self.assertRaises(ShinyAlert):
            self.route._step_around_obstacle(Mock(), 0, (0, 15))
        self.route._pulse.assert_called_once_with(("a",), 1.1)

    def test_ground_block_rejoins_current_fix_and_preserves_the_remaining_path(self):
        from src.route.navigation import RoutePathBlocked
        from src.route.store import RoutePose

        path = [RoutePose((x, 0), False) for x in (0, 7, 14, 26)]
        keys = Mock(interaction=self.device)
        locator = Mock()
        blocked = RoutePathBlocked("obstacle", next_index=2)
        self.route._follow_line = Mock(side_effect=[blocked, None])
        self.route._resting_position = Mock(side_effect=[(10, 0), (14, 0)])
        self.route._join_ground_path = Mock()
        self.route._follow_recording(locator, path, keys, None, after_transition=True)
        keys.set.assert_called_once_with()
        self.route._join_ground_path.assert_called_once_with(locator, path[2].xz)
        self.assertEqual(self.route._follow_line.call_args.args[1], path[2:])
        self.assertFalse(self.route._follow_line.call_args.kwargs["after_transition"])

    def test_ground_block_never_skips_failed_rejoin_or_stop(self):
        from ok.task.exceptions import TaskDisabledException

        from src.route.navigation import RoutePathBlocked
        from src.route.store import RoutePose

        path = [RoutePose((x, 0), False) for x in (0, 7, 14)]
        keys = Mock(interaction=self.device)
        self.route._follow_line = Mock(side_effect=RoutePathBlocked("obstacle", next_index=1))
        self.route._resting_position = Mock(return_value=(3, 0))
        self.route._join_ground_path = Mock()
        with self.assertRaises(RoutePathBlocked):
            self.route._follow_recording(Mock(), path, keys, None)
        self.route._join_ground_path.side_effect = TaskDisabledException()
        with self.assertRaises(TaskDisabledException):
            self.route._follow_recording(Mock(), path, keys, None)
        self.assertEqual(self.route._follow_line.call_count, 2)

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

    def test_focus_gap_releases_then_requires_fresh_recognition_to_resume_in_background(self):
        from ok.device.macos import MacFocusPending

        from src.core.base_mixin.runtime_mixin import RuntimeMixin
        from src.interaction.mouse import InputFocusError

        self.device.send_key_down("w")
        self.api.foreground.side_effect = MacFocusPending()
        with self.assertRaises(InputFocusError) as caught:
            self.device.keyboard()
        self.device.release_inputs()
        self.assertFalse(self.device.has_held_inputs)
        self.assertFalse(caught.exception.activate)
        self.api.foreground.side_effect = None
        self.route.executor.exit_event = threading.Event()
        self.route._recovering_focus = False
        self.route.logger = Mock()
        self.route.active_time = Mock(return_value=0.0)
        self.route.loop = Mock(return_value=range(2))
        self.route.is_loading_screen = Mock(return_value=False)
        self.route.next_frame.side_effect = ["unknown", "verified"]
        seen = []

        def recognize(frame):
            seen.append(frame)
            return frame == "verified"

        RuntimeMixin.recover_input_focus(self.route, caught.exception, recognize, time_out=4)
        self.assertEqual(seen, ["unknown", "verified"])
        self.assertEqual([c.args for c in self.api.key.call_args_list], [(22, "w", True), (22, "w", False)])
        self.api.mouse.assert_not_called()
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
                TaskExecutor._input_session(executor, task),
            ):
                task.run()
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
