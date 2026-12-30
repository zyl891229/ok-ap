"""Launch the Qt shell in an isolated process without a live target."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


def exercise_shell():
    import importlib
    import socket
    from unittest.mock import patch

    from ok import OK
    from ok.device import macos_native
    from PySide6.QtWidgets import QApplication

    from src.config import config

    settings = dict(config, check_mutex=False, analytics=None, trigger_tasks=[], mcp={"enabled": False})
    with (
        patch.object(socket.socket, "connect", side_effect=OSError("offline")),
        patch.object(macos_native, "windows", return_value=[]),
        patch.object(macos_native, "key") as keyboard,
        patch.object(macos_native, "mouse") as mouse,
    ):
        runtime = OK(settings)
        try:
            runtime.app.show_main_window()
            window = runtime.app.main_window
            assert window.isVisible()
            assert window.schedule_tab is None
            assert len(runtime.task_executor.onetime_tasks) == len(config["onetime_tasks"])
            for module, name in config["custom_tabs"]:
                page = window.findChild(getattr(importlib.import_module(module), name))
                assert page is not None, name
                window.switch_to(page)
                QApplication.processEvents()
                assert page.isVisible(), name
            keyboard.assert_not_called()
            mouse.assert_not_called()
        finally:
            runtime.quit()


@unittest.skipUnless(sys.platform == "darwin", "macOS Qt integration")
class TestMacGui(unittest.TestCase):
    def test_registered_pages(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as folder:
            for name in ("assets", "icons", "i18n"):
                (Path(folder) / name).symlink_to(root / name, target_is_directory=True)
            env = dict(
                os.environ, HOME=folder, PYTHONPATH=str(root), QT_QPA_PLATFORM="offscreen", OK_DISABLE_PYAPPIFY="1"
            )
            run = subprocess.run(
                [sys.executable, "-B", "-c", "from tests.test_macos_gui import exercise_shell; exercise_shell()"],
                env=env,
                cwd=folder,
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(run.returncode, 0, (run.stdout + run.stderr)[-2000:])
            self.assertNotIn("schtasks query failed", run.stdout + run.stderr)
