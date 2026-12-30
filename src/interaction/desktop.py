from ok.util.os_support import IS_MACOS

if IS_MACOS:
    from contextlib import contextmanager

    from ok import TriggerTask, og
    from ok.device.macos import MacFocusError, MacInteraction

    from src.interaction.key import require_input
    from src.interaction.key_mapping import key_mapping, normalize_key

    class GameInteraction(MacInteraction):
        # mac-ap waits for the mobile stick to settle after releasing a movement gesture.
        movement_settle_seconds = 0.37
        prefers_quantity_buttons = True
        # PlayCover can throttle the background game to five updates per second.
        mapped_tap_seconds = 0.23
        # Nine wheel ticks move one row. A size-84 reversal moved 394 px at 1108p.
        scroll_stick = (9, 84)

        @contextmanager
        def input_session(self, task):
            from src.core.base_game_task import BaseGameTask
            from src.interaction.playcover import MAP_BUTTON, MAP_SHORTCUTS

            with super().input_session(task):
                if isinstance(task, BaseGameTask) and not isinstance(task, TriggerTask):
                    with self.mapped_pointer(MAP_BUTTON, MAP_SHORTCUTS):
                        yield
                else:
                    yield

        def _guard(self, point=None):
            from src.interaction.mouse import InputFocusError

            try:
                return super()._guard(point)
            except MacFocusError as exc:
                raise InputFocusError(str(exc), hwnd=self.hwnd_window.hwnd, activate=False) from exc

        def normalize_key(self, key):
            return normalize_key(key)

        def watch(self):
            super().watch()
            task = self.session_task
            if task is None:
                return
            session = getattr(task, "queue_context", None)
            if session is not None:
                session.check_target()
                session.check()
            if getattr(task, "scheduler", None) is not None:
                task.next_frame()

        def resolve_key(self, key):
            return key_mapping.resolve(key)

        def authorize(self, control):
            require_input(normalize_key(control))

        def active_and_send_mouse_delta(self, dx=1, dy=1, activate=True, only_activate=False, delay=0.005, steps=5):
            if only_activate:
                return self.can_drive()
            from src.image.playcover_minimap import record_camera_turn

            stationary = not self.has_held_inputs
            sent = self.move_relative(dx, dy, steps=steps, delay=delay)
            expected = 0.0
            if stationary and sent and not dy and self.camera_step and self.keyboard():
                expected = max(-self.camera_step, min(dx, self.camera_step)) * 0.08
            record_camera_turn(expected)
            return sent

        def click_down(self, x, y, key="left"):
            return self.mouse_down(x, y, key=key)

        def click_up(self, key="left"):
            return self.mouse_up(key=key)

        def run_in_window(self, func, *args, **kwargs):
            self._guard()
            return func(*args, **kwargs)

        def run_at_window_pos(self, func, x, y, sleep_time=0.5, *args, **kwargs):
            self.move(x, y)
            self._wait(sleep_time)
            self._guard(self.capture.get_abs_cords(x, y))
            return func(*args, **kwargs)

    def dispatch_mouse(action, hwnd, *args, **kwargs):
        from src.interaction.mouse import InputFocusError

        device = og.device_manager.interaction
        if not isinstance(device, GameInteraction) or device.hwnd_window.hwnd != hwnd:
            raise InputFocusError("游戏窗口已改变", hwnd=hwnd, activate=False)
        return getattr(device, action)(*args, **kwargs)

else:
    from src.interaction.game_interaction import GameInteraction as GameInteraction


def pointer_setup_budget(task, calls):
    """Allow for per-gesture keymap installation and restoration on PlayCover."""
    interaction = getattr(getattr(task, "executor", None), "interaction", None)
    setup = getattr(type(interaction), "pointer_setup_budget", None)
    return setup(interaction, calls) if setup else 0.0
