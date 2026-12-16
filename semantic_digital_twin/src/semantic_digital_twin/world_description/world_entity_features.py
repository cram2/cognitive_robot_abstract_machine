"""
What a probabilistic model learns of the entities of a world that plans refer to, and
the entities of a world a drawn plan chooses among.
"""

from __future__ import annotations

from dataclasses import dataclass

from typing_extensions import Any

from krrood.parametrization.entity_candidates import EntityCandidates
from krrood.parametrization.feature_extraction.entity_features import (
    EntityFeature,
    EntityFeatures,
)
from krrood.patterns.classproperty import classproperty

from semantic_digital_twin.robots.robot_parts import RobotKinematicChain
from semantic_digital_twin.semantic_annotations.mixins import (
    HasRootKinematicStructureEntity,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_entity import (
    KinematicStructureEntity,
    SemanticAnnotation,
)

# %% features of world entities


@dataclass(kw_only=True)
class KinematicStructureEntityFeatures(EntityFeatures[KinematicStructureEntity]):
    """
    A kinematic structure entity is told apart by where it is in the world.
    """

    @classproperty
    def features(cls) -> tuple[EntityFeature, ...]:
        return tuple(
            EntityFeature(attribute_names=("global_pose", coordinate), value_type=float)
            for coordinate in ("x", "y", "z")
        )


@dataclass(kw_only=True)
class RootedSemanticAnnotationFeatures(EntityFeatures[HasRootKinematicStructureEntity]):
    """
    A semantic annotation with a root, a robot part included, is told apart by where its
    root is in the world.
    """

    @classproperty
    def features(cls) -> tuple[EntityFeature, ...]:
        return tuple(
            EntityFeature(
                attribute_names=("root", "global_pose", coordinate), value_type=float
            )
            for coordinate in ("x", "y", "z")
        )


@dataclass(kw_only=True)
class RobotKinematicChainFeatures(EntityFeatures[RobotKinematicChain]):
    """
    A kinematic chain of a robot, such as an arm, is told apart by where its tip is in
    the world, since chains of one robot often share their root.
    """

    @classproperty
    def features(cls) -> tuple[EntityFeature, ...]:
        return tuple(
            EntityFeature(
                attribute_names=("tip", "global_pose", coordinate), value_type=float
            )
            for coordinate in ("x", "y", "z")
        )


# %% candidates in a world


@dataclass(kw_only=True)
class WorldEntityCandidates(EntityCandidates):
    """
    The kinematic structure entities and semantic annotations of a world.
    """

    world: World
    """
    The world whose entities are the candidates.
    """

    @classproperty
    def entity_features(cls) -> tuple[type[EntityFeatures], ...]:
        """
        The features a model learns the entities of a world by, to choose among them.
        """
        return (
            KinematicStructureEntityFeatures,
            RobotKinematicChainFeatures,
            RootedSemanticAnnotationFeatures,
        )

    def candidates_of(self, *, entity_class: type) -> list[Any]:
        if issubclass(entity_class, SemanticAnnotation):
            return self.world.get_semantic_annotations_by_type(
                semantic_annotation_type=entity_class
            )
        if issubclass(entity_class, KinematicStructureEntity):
            return self.world.get_kinematic_structure_entity_by_type(
                entity_type=entity_class
            )
        return [
            entity
            for entity in (
                *self.world.semantic_annotations,
                *self.world.kinematic_structure_entities,
            )
            if isinstance(entity, entity_class)
        ]
