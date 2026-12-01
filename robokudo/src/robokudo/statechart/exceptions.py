"""
Errors of the nodes and the perception frame context of a RoboKudo statechart.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass

from robokudo.exceptions import RoboKudoError

# %% cameras


@dataclass(kw_only=True)
class UnknownCamera(RoboKudoError, LookupError):
    """
    Raised when a node names a camera that the perception frame context of its
    statechart does not hold.
    """

    camera_name: str
    """
    The name of the camera that was asked for.
    """

    known_camera_names: tuple[str, ...]
    """
    The names of the cameras the perception frame context holds.
    """

    def error_message(self) -> str:
        return (
            f"No camera is named {self.camera_name!r}; the perception frame context "
            f"holds {list(self.known_camera_names)}."
        )

    def suggest_correction(self) -> str:
        return (
            "name one of the cameras the perception frame context holds, or add the "
            "camera's interface to it under this name."
        )


# %% perception frames


@dataclass(kw_only=True)
class NoPerceptionFrameCaptured(RoboKudoError, LookupError):
    """
    Raised when a node reads the current perception frame before any node captured one.
    """

    def error_message(self) -> str:
        return "No perception frame was captured yet, so there is no CAS to work on."

    def suggest_correction(self) -> str:
        return (
            "place a camera reader node before the nodes that work on the perception "
            "frame."
        )
