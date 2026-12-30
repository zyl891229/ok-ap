"""PlayCover controls for this application's desktop adapter."""

from pathlib import Path

from src.image.team_portraits import SLOT_COUNT
from src.interaction.desktop import GameInteraction

MAP_BUTTON = "f6"
MAP_SHORTCUTS = ("m", "esc")


def desktop_config(executables):
    return {
        "exe": executables,
        "interaction": GameInteraction,
        "input_mode": "auto",
        "profile": Path(__file__).resolve().parents[2] / "assets/keymaps/AzurPromilia-Background.playmap",
        "movement": ("w", "d", "s", "a"),
        "camera": ("up", "right", "down", "left"),
        # One 160 ms joystick pulse measured 26 degrees. Navigation starts at 0.08 degrees/count.
        "camera_step": 26 / 0.08,
        "foreground_keys": ("m", "t", "esc", "alt", "h", "f", "enter"),
        "bindings": {
            "mouse:middle": "f6",
            "mouse:left": "f7",
            "e": "e",
            "q": "f8",
            "r": "f9",
            "space": "space",
            **{str(slot): str(slot) for slot in range(1, SLOT_COUNT + 1)},
        },
    }
