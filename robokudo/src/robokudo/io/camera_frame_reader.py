"""
Reading the frames of one camera, each into a fresh CAS.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass
from enum import Enum, auto

from typing_extensions import TYPE_CHECKING

from robokudo.cas import CAS

if TYPE_CHECKING:
    from semantic_digital_twin.world import World

    from robokudo.io.camera_interface import CameraInterface

# %% reasons a read took no frame


class FrameNotRead(Enum):
    """
    Why a read of a camera took no frame.
    """

    NOTHING_NEW = auto()
    """
    The camera holds no frame that no read has taken yet.
    """

    REJECTED = auto()
    """
    The camera held a new frame but discarded it while filling the CAS, for example
    because no camera pose is known for the frame's acquisition time.
    """


# %% camera frame reader


@dataclass(kw_only=True)
class CameraFrameReader:
    """
    Reads the frame its camera holds that no read has taken yet into a fresh CAS.
    """

    camera_interface: CameraInterface
    """
    The interface of the camera whose frames this reader reads.
    """

    def read_new_frame(self, *, world: World) -> CAS | FrameNotRead:
        """
        Read the frame the camera holds that no read has taken yet into a fresh CAS,
        placing the camera in `world`.

        :param world: The world perception perceives into.
        :return: The CAS holding the frame, or why no frame was read.
        """
        if not self.camera_interface.has_new_data():
            return FrameNotRead.NOTHING_NEW
        cas = CAS()
        if self.camera_interface.set_data(cas=cas, world=world) is False:
            return FrameNotRead.REJECTED
        return cas
