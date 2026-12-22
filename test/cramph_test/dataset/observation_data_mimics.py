"""
Observations that carry data, and nodes that observe them, standing in for a node
reporting what it found, such as a perception result.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from cramph.data_types import Observation, ObservationStateValue
from cramph.node import EndedByOwner, SucceedsOnObservingTrue, StatechartNode
from krrood_spatial_math.spatial_types import Pose3Dimensional

# %% observations carrying data


@dataclass(kw_only=True)
class FoundItems(Observation):
    """
    The items a search found, an observation that counts as true.
    """

    item_names: list[str]
    """
    The names of the items found.
    """


@dataclass(kw_only=True)
class SearchedPlaces(Observation):
    """
    The places a search looked at without finding anything, an observation that counts
    as false.
    """

    place_names: list[str]
    """
    The names of the places looked at.
    """

    @property
    def truth_value(self) -> ObservationStateValue:
        return ObservationStateValue.FALSE


@dataclass(kw_only=True)
class SeenPose(Observation):
    """
    Where something was seen, an observation whose value is a spatial type.
    """

    pose: Pose3Dimensional
    """
    The pose it was seen at.
    """


# %% nodes observing them


@dataclass(eq=False, repr=False, kw_only=True)
class NodeObservingTheGivenResult(EndedByOwner, StatechartNode):
    """
    A node whose :meth:`on_tick` returns :attr:`tick_result` and leaves ending it to its
    owner; a test changes :attr:`tick_result` between ticks.
    """

    tick_result: Observation | ObservationStateValue | None = None
    """
    What :meth:`on_tick` returns.
    """

    def on_tick(self) -> Observation | ObservationStateValue | None:
        """
        :return: :attr:`tick_result`.
        """
        return self.tick_result


@dataclass(eq=False, repr=False, kw_only=True)
class NodeSucceedingWithTheGivenResult(
    SucceedsOnObservingTrue, NodeObservingTheGivenResult
):
    """
    A node that succeeds on the first tick it observes a true :attr:`tick_result`.
    """


@dataclass(eq=False, repr=False, kw_only=True)
class NodeRecordingWhatItsPredecessorObserved(EndedByOwner, StatechartNode):
    """
    A node that, when it starts, takes what :attr:`predecessor` observed most recently.
    """

    predecessor: StatechartNode
    """
    The node whose observation data this node reads.
    """

    observation_seen_on_start: Observation | None = field(default=None, init=False)
    """
    The :attr:`~cramph.node.StatechartNode.last_observation_data` of :attr:`predecessor`
    when this node started.
    """

    def on_start(self) -> None:
        """
        Takes the latest observation data of :attr:`predecessor`.
        """
        self.observation_seen_on_start = self.predecessor.last_observation_data
