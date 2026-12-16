"""
What a probabilistic model learns of the entities of a world, and which entities of a
world a drawn value is chosen among.
"""

from __future__ import annotations

from krrood.parametrization.feature_extraction.feature_extractor import (
    FeatureExtractor,
)

from semantic_digital_twin.robots.daisy import DAiSy
from semantic_digital_twin.world_description.world_entity import Body
from semantic_digital_twin.world_description.world_entity_features import (
    WorldEntityCandidates,
)

# %% helpers


def learned_feature_names(*, entity: object) -> set[str]:
    """
    :param entity: An entity of a world.
    :return: The names of the features a model learns of it.
    """
    return {
        feature.get_clean_name_from_mapped_variable()
        for feature in FeatureExtractor.from_instances(
            instances=[entity], entity_features=WorldEntityCandidates.entity_features
        ).features
    }


# %% features of world entities


def test_a_body_is_learned_by_where_it_is(daisy_world):
    body = daisy_world.get_kinematic_structure_entity_by_type(entity_type=Body)[0]
    assert learned_feature_names(entity=body) == {
        "global_pose.x",
        "global_pose.y",
        "global_pose.z",
    }


def test_an_arm_is_learned_by_where_its_tip_is(daisy_world):
    daisy = daisy_world.get_semantic_annotations_by_type(
        semantic_annotation_type=DAiSy
    )[0]
    assert learned_feature_names(entity=daisy.left_arm) == {
        "tip.global_pose.x",
        "tip.global_pose.y",
        "tip.global_pose.z",
    }


# %% candidates in a world


def test_the_candidates_of_a_body_class_are_the_bodies_of_the_world(daisy_world):
    candidates = WorldEntityCandidates(world=daisy_world)
    assert candidates.candidates_of(
        entity_class=Body
    ) == daisy_world.get_kinematic_structure_entity_by_type(entity_type=Body)


def test_the_candidates_of_an_annotation_class_are_its_annotations(daisy_world):
    daisy = daisy_world.get_semantic_annotations_by_type(
        semantic_annotation_type=DAiSy
    )[0]
    end_effector_class = type(daisy.left_arm.end_effector)
    candidates = WorldEntityCandidates(world=daisy_world)
    assert candidates.candidates_of(
        entity_class=end_effector_class
    ) == daisy_world.get_semantic_annotations_by_type(
        semantic_annotation_type=end_effector_class
    )
