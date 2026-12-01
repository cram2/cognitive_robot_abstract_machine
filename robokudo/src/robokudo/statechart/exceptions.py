"""
Errors of the nodes and context extensions of a RoboKudo statechart.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass

from robokudo.exceptions import RoboKudoError

# %% cameras


@dataclass(kw_only=True)
class UnknownCamera(RoboKudoError, LookupError):
    """
    Raised when a node names a camera that the camera context of its statechart does not
    hold.
    """

    camera_name: str
    """
    The name of the camera that was asked for.
    """

    known_camera_names: tuple[str, ...]
    """
    The names of the cameras the camera context holds.
    """

    def error_message(self) -> str:
        return (
            f"No camera is named {self.camera_name!r}; the camera context holds "
            f"{list(self.known_camera_names)}."
        )

    def suggest_correction(self) -> str:
        return (
            "name one of the cameras the camera context holds, or add the camera's "
            "interface to it under this name."
        )
