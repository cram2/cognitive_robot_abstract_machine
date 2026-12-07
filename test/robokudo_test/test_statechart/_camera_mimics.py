"""
A camera whose frames the test delivers, for the tests of RoboKudo's camera reader node.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass, field
from enum import StrEnum

from semantic_digital_twin.world import World

from robokudo.cas import CAS
from robokudo.descriptors.camera_configs.base_camera_config import BaseCameraConfig
from robokudo.io.camera_interface import CameraInterface

# %% camera names


class CameraName(StrEnum):
    """
    The names the tests give their cameras in a :class:`.PerceptionFrameContext`.
    """

    CAMERA_OF_THE_TEST = "camera of the test"
    """
    The camera whose frames the test delivers.
    """

    SECOND_CAMERA_OF_THE_TEST = "second camera of the test"
    """
    Another camera whose frames the test delivers.
    """

    CAMERA_NOBODY_ADDED = "camera nobody added"
    """
    A camera no :class:`.PerceptionFrameContext` of the tests holds.
    """


# %% a camera the test delivers frames to


@dataclass(eq=False, kw_only=True)
class CameraDeliveringFramesOfTheTest(CameraInterface):
    """
    A camera that has an unread frame whenever the test says so, and records every CAS
    and world a reader filled from it.
    """

    has_unread_frame: bool = False
    """
    Whether the camera delivered a frame that no reader has read yet.
    """

    accepts_frames: bool = True
    """
    Whether a read keeps the frame it filled into a CAS; a rejected frame stays unread.
    """

    filled_cas_instances: list[CAS] = field(default_factory=list)
    """
    The CAS of every read, in order, the rejected ones included.
    """

    worlds_read_into: list[World] = field(default_factory=list)
    """
    The world of every read, in order.
    """

    def __post_init__(self) -> None:
        super().__init__(camera_config=BaseCameraConfig(interface_type="test"))

    def has_new_data(self) -> bool:
        """
        Differs from :meth:`~robokudo.io.camera_interface.CameraInterface.has_new_data`
        in reporting :attr:`has_unread_frame`.
        """
        return self.has_unread_frame

    def set_data(self, *, cas: CAS, world: World) -> bool:
        self.filled_cas_instances.append(cas)
        self.worlds_read_into.append(world)
        if self.accepts_frames:
            self.has_unread_frame = False
        return self.accepts_frames
