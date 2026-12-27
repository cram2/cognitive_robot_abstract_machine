"""
Statechart nodes standing in for perception: they observe where a body is and hand that
pose to other nodes as observation data.
"""

from __future__ import annotations

from dataclasses import dataclass

from cramph.data_types import Observation
from cramph.node import EndedByOwner, StatechartNode
from krrood_spatial_math.spatial_types import Pose3Dimensional
from semantic_digital_twin.world_description.world_entity import Body

# %% what is perceived


@dataclass(kw_only=True)
class PerceivedPose(Observation):
    """
    Where a body was seen, an observation that counts as true.
    """

    world_T_body: Pose3Dimensional
    """
    The pose the body was seen at, in the root of its world.
    """


# %% nodes observing it


@dataclass(eq=False, repr=False, kw_only=True)
class PerceivePose(EndedByOwner, StatechartNode):
    """
    Observes the pose of :attr:`perceived_body` anew on every tick.
    """

    perceived_body: Body
    """
    The body whose pose is read from the world instead of from a camera.
    """

    def on_tick(self) -> PerceivedPose:
        return PerceivedPose(world_T_body=self.perceived_body.global_pose)


@dataclass(eq=False, repr=False, kw_only=True)
class RelayPerceivedPose(EndedByOwner, StatechartNode):
    """
    Observes what :attr:`perception` observed on the tick before, and nothing until it
    observed anything.
    """

    perception: PerceivePose
    """
    The node whose observation data is passed on.
    """

    def on_tick(self) -> PerceivedPose | None:
        return self.perception.observation_data
