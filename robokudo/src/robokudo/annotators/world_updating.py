"""
Putting the objects a pass perceived into the world its pipeline perceives into.
"""

from __future__ import annotations

# %% Imports

import logging
from dataclasses import dataclass

from py_trees.common import Status
from typing_extensions import TYPE_CHECKING

from robokudo.annotators.core import BaseAnnotator
from robokudo.annotators.exceptions import CameraPoseOutsideWorldError
from robokudo.perception_beliefs import ObjectMatcher, PerceptionBelief
from robokudo.types.scene import ObjectHypothesis

if TYPE_CHECKING:
    from semantic_digital_twin.world import World

    from robokudo.cas import CAS

logger = logging.getLogger(__name__)

# %% World update


@dataclass(kw_only=True)
class PerceptionWorldUpdater:
    """
    Commit a frame's object hypotheses as beliefs in one world modification.
    """

    minimum_class_confidence: float = 0.5
    """
    Confidence required to assign a hypothesis to its classified object type.
    """

    def commit(self, *, cas: CAS, world: World) -> None:
        """
        Match and update perceived objects when the camera pose is available.

        :param cas: Observations and hypotheses from the completed perception pass.
        :param world: World in which to match and update perceived objects.
        :raises CameraPoseOutsideWorldError: The camera pose refers to a foreign frame.
        """
        observation = cas.camera_observation
        if (
            observation is None
            or observation.world_T_camera is None
            or observation.world_T_camera.reference_frame is None
        ):
            logger.warning("Leaving out a pass without a camera pose in the world.")
            return
        world_T_camera = observation.world_T_camera
        with world.modify_world():
            if world_T_camera.reference_frame not in world.kinematic_structure_entities:
                raise CameraPoseOutsideWorldError(
                    reference_frame_name=str(world_T_camera.reference_frame.name)
                )
            beliefs = [
                belief
                for hypothesis in cas.filter_annotations_by_type(
                    type_to_include=ObjectHypothesis
                )
                if (
                    belief := PerceptionBelief.from_hypothesis(
                        hypothesis=hypothesis,
                        world_T_camera=world_T_camera,
                        minimum_class_confidence=self.minimum_class_confidence,
                    )
                )
                is not None
            ]
            matches = ObjectMatcher().match(beliefs=beliefs, world=world)
            for belief in beliefs:
                object_in_world = matches.get(belief)
                if object_in_world is None:
                    belief.add_to_world(world=world)
                    continue
                belief.update_object_in_world(
                    object_in_world=object_in_world, world=world
                )


# %% World updating annotator


@dataclass(kw_only=True, eq=False)
class WorldUpdatingAnnotator(BaseAnnotator):
    """
    Puts the object hypotheses of the CAS into the world as beliefs: each belief updates
    the perceivable object it matches, as
    :meth:`PerceptionBelief.update_object_in_world` describes, or is added as a new
    object.

    The update is one modification of the world, which no other thread changes meanwhile
    and whose changes are published at its end.
    """

    minimum_class_confidence: float = PerceptionWorldUpdater.minimum_class_confidence
    """
    How confident a classification has to be for an object to be believed of the class
    it names; a less confident one is believed an :class:`UnknownObject`.
    """

    def update(self) -> Status:
        """
        Commit the current CAS as part of :meth:`BaseAnnotator.update`.
        """
        PerceptionWorldUpdater(
            minimum_class_confidence=self.minimum_class_confidence
        ).commit(cas=self.get_cas(), world=self.world)
        return Status.SUCCESS
