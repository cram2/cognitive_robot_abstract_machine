"""
Computing which pairs of links of a robot are not checked for collisions, and saving
them.
"""

from __future__ import annotations

from itertools import permutations
from pathlib import Path
from uuid import UUID

import pytest
from lxml import etree

from semantic_digital_twin.adapters.urdf import URDFParser
from semantic_digital_twin.adapters.exceptions import (
    DisabledPairsWithoutMatchingReasons,
)
from semantic_digital_twin.adapters.srdf import CollisionSRDF, SRDFAttribute
from semantic_digital_twin.collision_checking.collision_matrix import CollisionCheck
from semantic_digital_twin.collision_checking.collision_rules import (
    AllowCollisionBetweenFingers,
    AllowCollisionForAdjacentPairs,
    AllowDefaultInCollision,
    SelfCollisionMatrixRule,
)
from semantic_digital_twin.collision_checking.srdf_disabled_pairs import (
    DisableCollisionReason,
)
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.robots.minimal_robot import MinimalRobot
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.geometry import Box, Scale
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import Body

# %% robots


@pytest.fixture()
def robot() -> MinimalRobot:
    """
    :return: A robot with at least one pair of links for each reason that can be
        computed, and one pair that has to be checked.
    """
    urdf_file = (
        Path(__file__).parent / "resources" / "robot_with_every_disable_reason.urdf"
    )
    world = URDFParser.from_file(file_path=str(urdf_file)).create_world()
    return MinimalRobot.from_world(world=world)


def link_names(*, collision_check: CollisionCheck) -> frozenset[str]:
    """
    :return: The names of the links of a pair.
    """
    return frozenset(body.name.name for body in collision_check.bodies())


def collision_check_between(
    *, world: World, first_link: str, second_link: str
) -> CollisionCheck:
    """
    :return: The check between the two links of the world with these names.
    """
    return CollisionCheck.create_and_validate(
        body_a=world.get_body_by_name(name=first_link),
        body_b=world.get_body_by_name(name=second_link),
    )


# %% default state


@pytest.mark.parametrize(("lower", "upper"), [(1.0, 3.0), (-1.0, 1.0), (0.0, 1.0)])
def test_the_default_position_is_the_center_of_the_limits(
    robot: MinimalRobot, lower: float, upper: float
):
    world = robot._world
    carriage = world.get_body_by_name(name="carriage")
    degree_of_freedom = carriage.parent_connection.raw_dof
    with world.modify_world():
        degree_of_freedom.limits.lower.position = lower
        degree_of_freedom.limits.upper.position = upper
    rule = AllowDefaultInCollision(robot=robot, bodies=robot.bodies_with_collision)

    rule.set_robot_to_default_state(world=world)

    assert world.state[degree_of_freedom.id].position == pytest.approx(
        (lower + upper) / 2
    )


# %% computing


def test_each_computed_pair_has_the_reason_it_was_disabled_for(robot: MinimalRobot):
    """
    The carriage and the stopper only touch sometimes, so they have no reason.
    """
    reasons = SelfCollisionMatrixRule().compute_self_collision_matrix(
        robot=robot, number_of_tries_never=200
    )

    assert {
        link_names(collision_check=collision_check): reason
        for collision_check, reason in reasons.items()
    } == {
        frozenset({"base", "neck"}): DisableCollisionReason.Adjacent,
        frozenset({"neck", "top"}): DisableCollisionReason.Adjacent,
        frozenset({"base", "carriage"}): DisableCollisionReason.Adjacent,
        frozenset({"base", "post"}): DisableCollisionReason.Adjacent,
        frozenset({"base", "stopper"}): DisableCollisionReason.Adjacent,
        frozenset({"post", "stopper"}): DisableCollisionReason.Adjacent,
        frozenset({"carriage", "post"}): DisableCollisionReason.Default,
        frozenset({"base", "top"}): DisableCollisionReason.AlmostAlways,
        frozenset({"neck", "carriage"}): DisableCollisionReason.Never,
        frozenset({"neck", "post"}): DisableCollisionReason.Never,
        frozenset({"neck", "stopper"}): DisableCollisionReason.Never,
        frozenset({"top", "carriage"}): DisableCollisionReason.Never,
        frozenset({"top", "post"}): DisableCollisionReason.Never,
        frozenset({"top", "stopper"}): DisableCollisionReason.Never,
    }


def test_exactly_the_computed_pairs_without_disabled_links_have_reasons(
    robot: MinimalRobot,
):
    disabled_body = robot._world.get_body_by_name(name="post")
    rule = SelfCollisionMatrixRule(allowed_collision_bodies={disabled_body})

    reasons = rule.compute_self_collision_matrix(robot=robot, number_of_tries_never=200)

    assert reasons.keys() == rule.allowed_collision_pairs
    assert not any(
        disabled_body in collision_check.bodies() for collision_check in reasons
    )


def test_fingers_that_are_not_adjacent_are_disabled_for_an_unknown_reason(
    pr2_world_state_reset: World,
):
    """
    SRDF files have no reason for fingers that touch when their gripper closes.
    """
    pr2 = pr2_world_state_reset.get_semantic_annotations_by_type(
        semantic_annotation_type=PR2
    )[0]
    adjacent_rule = AllowCollisionForAdjacentPairs()
    adjacent_rule.update(world=pr2_world_state_reset)
    finger_rule = AllowCollisionBetweenFingers(robot=pr2)
    finger_rule.update(world=pr2_world_state_reset)

    reasons = SelfCollisionMatrixRule().compute_self_collision_matrix(
        robot=pr2, number_of_tries_always=1, number_of_tries_never=100
    )

    assert {
        collision_check
        for collision_check, reason in reasons.items()
        if reason is DisableCollisionReason.Unknown
    } == finger_rule.allowed_collision_pairs - adjacent_rule.allowed_collision_pairs


# %% saving


@pytest.mark.parametrize("id_numbers", permutations(range(3)))
def test_saved_pairs_are_sorted_by_name_whatever_the_ids_of_the_bodies(
    id_numbers: tuple[int, ...], tmp_path: Path
):
    """
    Names are compared link by link, as joined names would put the pair of `arm_tip` and
    `base` first.
    """
    arm, arm_tip, base = (
        Body(
            name=PrefixedName(name=name),
            id=UUID(int=id_number),
            collision=ShapeCollection(shapes=[Box(scale=Scale(x=1, y=1, z=1))]),
        )
        for name, id_number in zip(("arm", "arm_tip", "base"), id_numbers, strict=True)
    )
    rule = SelfCollisionMatrixRule(
        allowed_collision_pairs={
            CollisionCheck.create_and_validate(body_a=base, body_b=arm_tip),
            CollisionCheck.create_and_validate(body_a=base, body_b=arm),
            CollisionCheck.create_and_validate(body_a=arm_tip, body_b=arm),
        }
    )
    srdf_file = tmp_path / "saved.srdf"

    CollisionSRDF(srdf_file=srdf_file).save_self_collision_matrix(
        rule=rule,
        reasons={
            collision_check: DisableCollisionReason.Unknown
            for collision_check in rule.allowed_collision_pairs
        },
        robot_name="robot",
    )

    assert [
        (
            element.get(SRDFAttribute.FIRST_LINK),
            element.get(SRDFAttribute.SECOND_LINK),
        )
        for element in etree.parse(srdf_file).getroot()
    ] == [("arm", "arm_tip"), ("arm", "base"), ("arm_tip", "base")]



def test_saved_reasons_are_loaded_again(robot: MinimalRobot, tmp_path: Path):
    """
    Each disabled pair is saved with its own reason.
    """
    world = robot._world
    reasons = {
        collision_check_between(
            world=world, first_link="base", second_link="neck"
        ): DisableCollisionReason.Adjacent,
        collision_check_between(
            world=world, first_link="carriage", second_link="post"
        ): DisableCollisionReason.Default,
        collision_check_between(
            world=world, first_link="top", second_link="stopper"
        ): DisableCollisionReason.Never,
    }
    collision_srdf = CollisionSRDF(srdf_file=tmp_path / "saved.srdf")

    collision_srdf.save_self_collision_matrix(
        rule=SelfCollisionMatrixRule(allowed_collision_pairs=set(reasons)),
        reasons=reasons,
        robot_name="robot",
    )

    assert collision_srdf.load_disabled_pair_reasons(world=world) == reasons


@pytest.mark.parametrize(
    ("reason_pairs", "allowed_pairs"),
    [
        ((("base", "neck"),), (("base", "neck"), ("top", "post"))),
        ((("base", "neck"), ("top", "post")), (("base", "neck"),)),
    ],
    ids=["a disabled pair has no reason", "a reason is given for an enabled pair"],
)
def test_the_reasons_have_to_be_for_exactly_the_disabled_pairs(
    robot: MinimalRobot,
    tmp_path: Path,
    reason_pairs: tuple[tuple[str, str], ...],
    allowed_pairs: tuple[tuple[str, str], ...],
):
    """
    Nothing is saved when a reason is missing or left over, so no pair is saved with a
    made-up reason.
    """
    world = robot._world
    srdf_file = tmp_path / "saved.srdf"

    with pytest.raises(DisabledPairsWithoutMatchingReasons):
        CollisionSRDF(srdf_file=srdf_file).save_self_collision_matrix(
            rule=SelfCollisionMatrixRule(
                allowed_collision_pairs={
                    collision_check_between(
                        world=world, first_link=first_link, second_link=second_link
                    )
                    for first_link, second_link in allowed_pairs
                }
            ),
            reasons={
                collision_check_between(
                    world=world, first_link=first_link, second_link=second_link
                ): DisableCollisionReason.Unknown
                for first_link, second_link in reason_pairs
            },
            robot_name="robot",
        )
    assert not srdf_file.exists()


# %% loading


def test_reasons_are_loaded_whatever_the_format_of_a_pair(robot: MinimalRobot):
    """
    Both element names disable a pair, and a missing reason and one that is not known
    are both loaded as unknown.
    """
    world = robot._world
    srdf_file = Path(__file__).parent / "resources" / "disabled_pairs.srdf"

    reasons = CollisionSRDF(srdf_file=srdf_file).load_disabled_pair_reasons(
        world=world
    )

    assert reasons == {
        collision_check_between(
            world=world, first_link="base", second_link="neck"
        ): DisableCollisionReason.Adjacent,
        collision_check_between(
            world=world, first_link="base", second_link="top"
        ): DisableCollisionReason.Never,
        collision_check_between(
            world=world, first_link="neck", second_link="top"
        ): DisableCollisionReason.Unknown,
        collision_check_between(
            world=world, first_link="carriage", second_link="neck"
        ): DisableCollisionReason.Unknown,
    }
