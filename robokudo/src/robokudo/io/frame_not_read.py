"""
The reasons a read of a camera can take no frame.
"""

from __future__ import annotations

# %% Imports

from enum import Enum, auto

# %% reasons a read took no frame


# Kept out of robokudo.io.camera_interface, which ModuleLoader.load_io may reload: a
# reload would create a second enum, whose members callers holding the first one miss.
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
