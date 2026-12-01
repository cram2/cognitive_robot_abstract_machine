"""
Reading the frames of one camera, each into a fresh CAS.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass

from typing_extensions import TYPE_CHECKING

from robokudo.cas import CAS

if TYPE_CHECKING:
    from semantic_digital_twin.world import World

    from robokudo.io.camera_interface import CameraInterface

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

    def read_new_frame(self, *, world: World) -> CAS | None:
        """
        Read the frame the camera holds that no read has taken yet into a fresh CAS,
        placing the camera in `world`.

        :param world: The world perception perceives into.
        :return: The CAS holding the frame, or :obj:`None` while the camera holds no
            such frame or rejected the one it holds.
        """
        if not self.camera_interface.has_new_data():
            return None
        cas = CAS()
        if self.camera_interface.set_data(cas=cas, world=world) is False:
            return None
        return cas
