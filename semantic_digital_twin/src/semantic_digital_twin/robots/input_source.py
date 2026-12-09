"""
Where robot parts read their state from: the world they stand in, or the robot's own
topics.
"""

from __future__ import annotations

from abc import ABC
from dataclasses import dataclass
from enum import StrEnum

# %% where a robot part is read from


@dataclass(kw_only=True)
class InputSource(ABC):
    """
    Where a robot part is read from, either the world it stands in or the robot itself.
    """

    def close(self) -> None:
        """
        Release the resources used to read the part.

        Does nothing by default, as a source reading the world holds none.
        """


class RobotTopic(StrEnum):
    """
    Topics a robot publishes the state of its parts on, as spelled by every robot that
    follows the ROS conventions.

    ..note:: A robot that names one of them differently spells it in its own topic enum.
    """

    JOINT_STATES = "joint_states"


# %% joint positions


@dataclass(kw_only=True)
class JointPositionSource(InputSource, ABC):
    """
    Where the positions of a robot part's joints come from.
    """


@dataclass(kw_only=True)
class SimulatedJointPositionSource(JointPositionSource):
    """
    A source that leaves the joint positions the world already holds, as the simulator
    integrates them.
    """


# %% base pose


@dataclass(kw_only=True)
class BasePoseSource(InputSource, ABC):
    """
    Where the pose of a mobile base comes from.
    """


@dataclass(kw_only=True)
class SimulatedBasePoseSource(BasePoseSource):
    """
    A source that leaves the drive origin the world already holds, as the simulator
    integrates it.
    """
