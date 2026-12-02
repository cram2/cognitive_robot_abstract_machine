"""
Inputs that keep the world state in sync with external sources of truth.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from typing_extensions import TYPE_CHECKING

from semantic_digital_twin.exceptions import InputAlreadyAddedError
from semantic_digital_twin.world import World

if TYPE_CHECKING:
    from semantic_digital_twin.robots.robot_part_mixins import HasInputSource
    from semantic_digital_twin.robots.robot_parts import AbstractRobot

# %% base classes


@dataclass
class InputSynchronizer(ABC):
    """
    Writes an external source of truth, e.g. a robot's joint states, into the world
    state.
    """

    world: World
    """
    The world whose state is kept in sync with the external source.
    """

    @abstractmethod
    def apply(self) -> bool:
        """
        Write the most recent input into the world state.

        :return: Whether anything was written.
        """

    def rewriting_every_cycle(self) -> InputSynchronizer:
        """
        :return: An input that writes what it last read in every cycle, for a loop that
            moves the world state away from it between cycles.

        Defaults to this input, which already writes whatever it holds whenever it is
        applied.
        """
        return self

    def close(self) -> None:
        """
        Release the resources used to receive inputs.

        Does nothing by default, as an input that receives nothing holds none.
        """
        return None


@dataclass
class WorldStateInputs:
    """
    All inputs that one loop applies before it computes anything.
    """

    world: World
    """
    The world whose state is written and whose observers are notified.
    """

    synchronizers: list[InputSynchronizer] = field(default_factory=list)
    """
    The inputs, applied in the order they were added.
    """

    reapplies_inputs: bool = False
    """
    Whether this loop needs its inputs written again in every cycle, as a loop does that
    moves the world state away from what it last read.
    """

    added_inputs: list[InputSynchronizer] = field(default_factory=list, init=False)
    """
    The inputs added to this loop, as they were handed to it rather than as they are
    applied.
    """

    def add_robot_inputs(self, robot: AbstractRobot) -> None:
        """
        Apply everything the parts of a robot are read from in this loop from now on.

        Parts that are read from the world they stand in need nothing applied and are
        therefore left out.

        :param robot: The robot whose inputs are added.
        """
        for synchronizer in robot.get_input_synchronizers():
            self.add_input(synchronizer)

    def add_robot_part_input(self, robot_part: HasInputSource) -> None:
        """
        Apply what one part of a robot is read from in this loop from now on.

        A part that is read from the world it stands in needs nothing applied and is
        therefore left out.

        :param robot_part: The part whose input is added.
        """
        if not isinstance(robot_part.source, InputSynchronizer):
            return
        self.add_input(robot_part.source)

    def add_input(self, synchronizer: InputSynchronizer) -> None:
        """
        Apply the given input in this loop from now on, in the way this loop needs it.

        :param synchronizer: The input to add.
        :raises InputAlreadyAddedError: If the input was already added to this loop.
        """
        if any(added_input is synchronizer for added_input in self.added_inputs):
            raise InputAlreadyAddedError(synchronizer=synchronizer)
        self.added_inputs.append(synchronizer)
        if self.reapplies_inputs:
            synchronizer = synchronizer.rewriting_every_cycle()
        self.synchronizers.append(synchronizer)

    def apply_inputs(self) -> bool:
        """
        Write all inputs into the world state, in the order they were added.

        :return: Whether any of them wrote something.
        """
        wrote_something = False
        for synchronizer in self.synchronizers:
            wrote_something |= synchronizer.apply()
        return wrote_something

    def synchronize(self) -> None:
        """
        Write all inputs into the world state and announce the change.

        Nothing is announced when no input wrote, because announcing recomputes the
        forward kinematics and reaches every observer of the world. Inputs that announce
        what they write themselves are part of the one announcement.
        """
        with self.world.batch_state_changes():
            if self.apply_inputs():
                self.announce_state()

    def synchronize_and_announce(self) -> None:
        """
        Write all inputs into the world state and announce the state even if no input
        wrote.

        Use this where nothing else announces, so that the observers of the world do not
        go stale. As in :meth:`synchronize`, there is one announcement for all inputs.
        """
        with self.world.batch_state_changes():
            self.apply_inputs()
            self.announce_state()

    def announce_state(self) -> None:
        """
        Hand the current world state to the observers of the world.

        Nothing is announced while the world model is being modified, because the
        observers would see an inconsistent model.
        """
        if self.world.world_is_being_modified:
            return
        self.world.notify_state_change()
