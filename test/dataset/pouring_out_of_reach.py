"""
A PR2 in the apartment pouring from a held cup into a bowl it was driven too far back
from, for tests of motions blocked by position limits that no earlier node explains.
"""

from __future__ import annotations

from enum import Enum

# %% where the bowl and the base stand


class PouringOutOfReach(float, Enum):
    """
    Places in the apartment's map frame, in meters.
    """

    BOWL_X = 2.4
    """
    How far along the map's x axis the bowl stands.
    """

    BOWL_Y = 2.2
    """
    How far along the map's y axis the bowl stands, and the base with it.
    """

    BOWL_HEIGHT = 1.0
    """
    How high the bowl stands.
    """

    BASE_X = 1.25
    """
    Where the base is driven to along the map's x axis, too far back for the pour to
    reach the bowl.
    """


# %% the bodies of the bowl and the cup


class PouringBodySize(float, Enum):
    """
    Edge lengths of the box shaped bowl and cup, in meters.
    """

    BOWL_WIDTH = 0.2
    """
    The bowl's length and width.
    """

    BOWL_DEPTH = 0.1
    """
    The bowl's height.
    """

    CUP_WIDTH = 0.04
    """
    The cup's length and width.
    """

    CUP_HEIGHT = 0.2
    """
    The cup's height.
    """

    CUP_BELOW_TOOL_FRAME = -0.08
    """
    How far along the tool frame's z axis the cup is held from the tool frame.
    """
