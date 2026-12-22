"""
The world updates Giskard exchanges with its peers around a run, and what it has to
catch up with before it may read the world.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from krrood_synchronization.exceptions import DivergedFromPublisherError
from krrood_synchronization.messages import MessageOrigin, StreamPosition
from krrood_synchronization.stream_participants import PublicationProgress
from semantic_digital_twin.adapters.ros.world_synchronizer import (
    ModelReloadSynchronizer,
    WorldSynchronizer,
)


# %% the world of Giskard


@dataclass(kw_only=True)
class IncomingWorldUpdates:
    """
    The world updates other processes sent to Giskard.

    The updates arrive on a ros thread but are applied on the thread that owns the
    world, so that the world cannot change in the middle of a control cycle. This class
    answers the questions the loops of Giskard have about them: what may be applied right
    now, whether the structure of the world is about to change, and whether the world
    caught up with a given publisher.
    """

    world_synchronizer: WorldSynchronizer
    """
    Delivers the model and state updates of other processes.
    """

    model_reload_synchronizer: ModelReloadSynchronizer | None = None
    """
    Delivers requests to replace the whole world model.

    ``None`` when no database is configured, in which case a reload cannot be received.
    """

    @property
    def has_pending_model_change(self) -> bool:
        """
        Whether a change of the structure of the world is waiting to be applied.

        Anything compiled against the current structure becomes invalid once it is, so a
        running motion has to end before it can be applied.
        """
        if self.world_synchronizer.has_buffered_model_modification:
            return True
        if self.model_reload_synchronizer is None:
            return False
        return self.model_reload_synchronizer.has_pending_reload

    def apply_state_updates(self) -> None:
        """
        Apply the state that arrived before the next model change.
        """
        self.world_synchronizer.apply_missed_state_updates()

    def apply_all(self) -> None:
        """
        Apply everything that was received.

        Only safe while nothing is compiled against the structure of the world.
        """
        self.world_synchronizer.apply_missed_messages()
        if self.model_reload_synchronizer is None:
            return
        self.model_reload_synchronizer.apply_pending_reload()

    def has_caught_up_with(self, *, position: StreamPosition) -> bool:
        """
        Whether the world contains everything the publisher of ``position`` sent up to
        it, because it applied it or because it published it itself.
        """
        return self.world_synchronizer.has_caught_up_with(position=position)

    def divergence_from(
        self, *, publisher: MessageOrigin
    ) -> DivergedFromPublisherError | None:
        """
        :param publisher: Another process.
        :return: The first failure to apply an update of ``publisher`` to the world, or
            ``None`` if every update of it was applied.
        """
        return self.world_synchronizer.divergence_from(publisher=publisher)


@dataclass(kw_only=True)
class OutgoingWorldUpdates:
    """
    The changes of Giskard's world that the current run published to other processes.

    A peer reading its world while or after Giskard takes part in a run first has to
    catch up with them.
    """

    world_synchronizer: PublicationProgress
    """
    Publishes the changes of Giskard's world.
    """

    _published_sequence_number_before_goal: int = field(init=False, default=0)
    """
    How far Giskard's world had published when the current run was prepared.
    """

    def start_goal(self) -> None:
        """
        Count only what is published from now on as a change of the current run.
        """
        self._published_sequence_number_before_goal = (
            self.world_synchronizer.published_sequence_number
        )

    def published_position_of_goal(self) -> StreamPosition | None:
        """
        The position Giskard's world published up to during the current run, or ``None``
        if the run published nothing.
        """
        if (
            self.world_synchronizer.published_sequence_number
            == self._published_sequence_number_before_goal
        ):
            return None
        return self.world_synchronizer.latest_published_position
