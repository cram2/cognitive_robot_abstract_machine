"""
Tests of the locations that say where a robot can stand to reach or see a target.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from itertools import islice

import numpy as np
import pytest
from typing_extensions import Iterator

from coraplex.locations.base import Location
from coraplex.locations.costmaps import RingCostmap
from coraplex.locations.locations import ReachabilityLocation, VisibilityLocation
from coraplex.plans.context_extensions import RobotAccess, StatementGrounding
from semantic_digital_twin.specifications.robots import RobotSpecification
from semantic_digital_twin.specifications.worlds import WorldSpecification
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.exceptions import ParsingError
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.semantic_annotations.semantic_annotations import Milk
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from krrood_spatial_math.spatial_types import Pose3Dimensional
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import FixedConnection
from semantic_digital_twin.world_description.geometry import Box, Scale
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import Body
from ..plan_running import context_of, robot_extensions, with_grounding
from ..sampling import SAMPLING_SEED

# %% test doubles


@dataclass(kw_only=True)
class RecordsHowItWasSampled(Location):
    """
    Yields one candidate and records how many samples it was asked for.
    """

    pose: Pose3Dimensional
    """
    The single candidate to yield.
    """

    sampled_with: list[int] = field(default_factory=list)
    """
    One entry per call: the number of samples it was asked for.
    """

    def candidates(self) -> Iterator[Pose3Dimensional]:
        self.sampled_with.append(self.number_of_samples)
        return iter([self.pose])


# %% a specification-built world whose odom is displaced

# The drive is an OmniDrive, which represents x, y and yaw only, so the odom offset stays
# in that plane.
_ODOM = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
    x=0.5, y=0.5, z=0, yaw=np.pi / 2
)


def _world_with_a_robot_behind_a_displaced_odom(
    world_T_odometry: HomogeneousTransformationMatrix3Dimensional,
) -> World:
    """
    A world holding nothing but a PR2, reached through a displaced odom.
    """
    specification = WorldSpecification(
        world_source=None,
        robots=[
            RobotSpecification(
                semantic_annotation_type=PR2, localization_pose=world_T_odometry
            )
        ],
    )
    try:
        return specification.create_world()
    except ParsingError as error:
        pytest.skip(f"PR2 URDF not available: {error}")


@pytest.fixture(scope="session")
def _single_robot_world_setup() -> World:
    return _world_with_a_robot_behind_a_displaced_odom(_ODOM)


@pytest.fixture
def single_robot_world(_single_robot_world_setup):
    world = deepcopy(_single_robot_world_setup)
    robot = world.get_semantic_annotations_by_type(semantic_annotation_type=PR2)[0]
    return world, robot, robot_extensions(robot)


def _candidate(world: World) -> Pose3Dimensional:
    return Pose3Dimensional.from_xyz_rpy(
        x=1.3, y=2.0, z=0.0, yaw=0.25, reference_frame=world.root
    )


# %% a location samples its candidates on its own terms


def test_a_location_samples_on_the_terms_it_was_given(single_robot_world):
    world, robot, extensions = single_robot_world
    location = RecordsHowItWasSampled(pose=_candidate(world), number_of_samples=17)

    list(islice(iter(location), 1))

    assert location.sampled_with == [17]


def test_a_location_samples_nothing_before_it_is_consumed(single_robot_world):
    """
    A location handed to a plan as a domain is only sampled from once the plan asks for
    a pose, so it reflects the world at that moment.
    """
    world, robot, extensions = single_robot_world
    location = RecordsHowItWasSampled(pose=_candidate(world))

    candidates = iter(location)
    assert location.sampled_with == []

    next(candidates)
    assert location.sampled_with == [location.number_of_samples]


def test_a_location_grounds_to_its_first_candidate(single_robot_world):
    world, robot, extensions = single_robot_world
    location = RecordsHowItWasSampled(pose=_candidate(world))

    assert location.ground() is location.pose


def test_a_location_that_does_not_say_how_it_samples_cannot_be_built():
    """
    A location inherits no sampling of its own, so one that leaves the terms unanswered
    is refused where it is defined rather than silently offering nothing at runtime.
    """

    @dataclass(kw_only=True)
    class SaysNothingAboutTheTerms(Location):
        pass

    with pytest.raises(TypeError):
        SaysNothingAboutTheTerms()


# %% how far a reachability location stands from its target


REACHABILITY_TARGET_POSITION = (2.0, 2.0, 0.9)
"""
Position of the target a reachability location is built around, clear of the robot.
"""

REACH_FRACTION = 0.5
"""
The fraction of the arm's length the sampled ring is asked to stand off by, chosen away
from the default so the parameter is what the sampling follows.
"""


def test_a_ring_from_the_arm_reach_distance_stands_off_by_the_reach_fraction(
    single_robot_world,
):
    """
    The standing distance follows the reach fraction, so tuning it moves the robot.
    """
    world, robot, extensions = single_robot_world
    target = Pose3Dimensional.from_xyz_rpy(
        x=REACHABILITY_TARGET_POSITION[0],
        y=REACHABILITY_TARGET_POSITION[1],
        z=REACHABILITY_TARGET_POSITION[2],
        reference_frame=world.root,
    )
    # approximate_length returns a symbolic scalar, and so does the distance derived
    # from it, which compares as unequal to a float under pytest.approx no matter the
    # tolerance.
    arm = robot.right_arm
    expected_distance = float(arm.approximate_length()) * REACH_FRACTION
    location = ReachabilityLocation(
        target_pose=target, arm=arm, context=context_of(extensions)
    )

    ring = RingCostmap.from_arm_reach_distance(
        arm=arm,
        origin=target,
        reach_fraction=REACH_FRACTION,
        resolution=location.map_resolution,
        cells=location.map_cells,
        standard_deviation=location.ring_standard_deviation,
    )

    assert float(ring.distance) == pytest.approx(expected_distance)


POSES_CHECKED = 400
"""
How many of the standing poses a reachability location offers are checked.
"""


def _horizontal_distance(pose: Pose3Dimensional, target: Pose3Dimensional) -> float:
    """
    :return: How far `pose` stands from `target` along the floor.
    """
    return float(
        np.linalg.norm(pose.position.to_np()[:2] - target.position.to_np()[:2])
    )


def test_a_reachability_location_stands_around_the_reach_fraction_of_the_arm(
    single_robot_world,
):
    """
    The ring the candidates are sampled from is centred on the stand-off distance, so
    the poses offered stand that far off on the whole.
    """
    world, robot, extensions = single_robot_world
    target = Pose3Dimensional.from_xyz_rpy(
        x=REACHABILITY_TARGET_POSITION[0],
        y=REACHABILITY_TARGET_POSITION[1],
        z=REACHABILITY_TARGET_POSITION[2],
        reference_frame=world.root,
    )
    arm = robot.right_arm
    location = ReachabilityLocation(
        target_pose=target,
        arm=arm,
        context=context_of(extensions),
        reach_fraction=REACH_FRACTION,
    )
    ring = RingCostmap.from_arm_reach_distance(
        arm=arm,
        origin=target,
        reach_fraction=REACH_FRACTION,
        resolution=location.map_resolution,
        cells=location.map_cells,
        standard_deviation=location.ring_standard_deviation,
    )

    stand_offs = [
        _horizontal_distance(pose, target)
        for pose in islice(location.candidates(), POSES_CHECKED)
    ]

    assert float(np.median(stand_offs)) == pytest.approx(
        float(ring.distance), abs=ring.standard_deviation * ring.resolution
    )


def test_a_reachability_location_offers_no_standing_pose_farther_than_the_arm_is_long(
    single_robot_world,
):
    """
    A target farther from where the robot stands than its arm is long cannot be reached
    from there, so such a standing pose is not worth trying.
    """
    world, robot, extensions = single_robot_world
    target = Pose3Dimensional.from_xyz_rpy(
        x=REACHABILITY_TARGET_POSITION[0],
        y=REACHABILITY_TARGET_POSITION[1],
        z=REACHABILITY_TARGET_POSITION[2],
        reference_frame=world.root,
    )
    arm = robot.right_arm
    location = ReachabilityLocation(
        target_pose=target, arm=arm, context=context_of(extensions)
    )
    sampled = islice(
        location.costmap().sample(
            number_of_samples=location.number_of_samples, seed=location.sampling_seed
        ),
        POSES_CHECKED,
    )
    assert any(
        _horizontal_distance(pose, target) > float(arm.approximate_length())
        for pose in sampled
    ), "the map has to offer a pose out of reach for leaving it out to show"

    offered = islice(location.candidates(), POSES_CHECKED)

    assert max(_horizontal_distance(pose, target) for pose in offered) <= float(
        arm.approximate_length()
    )


def test_a_reachability_location_offers_the_poses_in_reach_in_the_order_sampled(
    single_robot_world,
):
    """
    Leaving out what is out of reach does not change which of the remaining poses come
    first, so a plan that found a standing pose before still finds the same one.
    """
    world, robot, extensions = single_robot_world
    target = Pose3Dimensional.from_xyz_rpy(
        x=REACHABILITY_TARGET_POSITION[0],
        y=REACHABILITY_TARGET_POSITION[1],
        z=REACHABILITY_TARGET_POSITION[2],
        reference_frame=world.root,
    )
    arm = robot.right_arm
    location = ReachabilityLocation(
        target_pose=target, arm=arm, context=context_of(extensions)
    )
    in_reach = [
        pose.position.to_np()[:2]
        for pose in islice(
            location.costmap().sample(
                number_of_samples=location.number_of_samples,
                seed=location.sampling_seed,
            ),
            POSES_CHECKED,
        )
        if _horizontal_distance(pose, target) <= float(arm.approximate_length())
    ]

    offered = [
        pose.position.to_np()[:2]
        for pose in islice(location.candidates(), len(in_reach))
    ]

    np.testing.assert_allclose(offered, in_reach)


# %% a reachability location stands around the target it is given


def _box_in(world: World) -> Milk:
    """
    A graspable box with collision geometry, standing away from the robot.
    """
    body = Body(
        name=PrefixedName(name="box"),
        collision=ShapeCollection(shapes=[Box(scale=Scale(x=0.1, y=0.1, z=0.2))]),
    )
    graspable = Milk(root=body)
    with world.modify_world():
        world.add_connection(
            connection=FixedConnection(
                parent=world.root,
                child=body,
                parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=-1.0, y=-1.0, z=0.9
                ),
            )
        )
        world.add_semantic_annotation(semantic_annotation=graspable)
    return graspable


def test_a_reachability_location_is_sampled_around_its_target(single_robot_world):
    world, robot, extensions = single_robot_world
    target = Pose3Dimensional.from_xyz_rpy(
        x=REACHABILITY_TARGET_POSITION[0],
        y=REACHABILITY_TARGET_POSITION[1],
        z=REACHABILITY_TARGET_POSITION[2],
        reference_frame=world.root,
    )

    location = ReachabilityLocation(
        target_pose=target, arm=robot.right_arm, context=context_of(extensions)
    )

    np.testing.assert_allclose(
        location.costmap().origin.position.to_np()[:2],
        target.position.to_np()[:2],
    )


def test_a_reachability_location_samples_afresh_without_one(single_robot_world):
    """
    Left unseeded a plan explores the region differently each run, which is what makes
    sampling from the map worth more than ranking it.
    """
    world, robot, extensions = single_robot_world

    location = ReachabilityLocation(
        target_pose=_box_in(world).root.global_pose,
        arm=robot.right_arm,
        context=context_of(with_grounding(extensions, sampling_seed=None)),
    )

    assert location.sampling_seed is None


# %% a location reflects the world when it is sampled from


def test_a_costmap_location_builds_its_costmap_only_when_sampled_from(
    single_robot_world, monkeypatch
):
    """
    Handing a location to a plan must not build its costmap, so the map describes the
    world as the plan finds it when it gets there.
    """
    world, robot, extensions = single_robot_world
    location = ReachabilityLocation(
        target_pose=_box_in(world).root.global_pose,
        arm=robot.right_arm,
        context=context_of(extensions),
    )
    built = []
    build_costmap = ReachabilityLocation.costmap
    monkeypatch.setattr(
        ReachabilityLocation,
        "costmap",
        lambda self: built.append(True) or build_costmap(self),
    )

    candidates = iter(location)
    assert built == []

    next(candidates)
    assert built == [True]


def test_a_target_given_in_a_body_frame_follows_the_body(single_robot_world):
    """
    A target named relative to a body is where that body is when the location is sampled
    from, not where it was when the location was made.
    """
    world, robot, extensions = single_robot_world
    box = _box_in(world).root
    location = ReachabilityLocation(
        target_pose=Pose3Dimensional(reference_frame=box),
        arm=robot.right_arm,
        context=context_of(extensions),
    )
    with world.modify_world():
        box.parent_connection.update_parent_T_connection(
            parent_T_connection=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=REACHABILITY_TARGET_POSITION[0],
                y=REACHABILITY_TARGET_POSITION[1],
                z=REACHABILITY_TARGET_POSITION[2],
            )
        )

    np.testing.assert_allclose(
        location.costmap().origin.position.to_np()[:2],
        box.global_pose.position.to_np()[:2],
    )


# %% seeing a target


def test_a_visibility_location_offers_poses_facing_its_target(single_robot_world):
    """
    A pose to see a target from is only any use looking at it.
    """
    world, robot, extensions = single_robot_world
    target = Pose3Dimensional.from_xyz_rpy(
        x=REACHABILITY_TARGET_POSITION[0],
        y=REACHABILITY_TARGET_POSITION[1],
        z=REACHABILITY_TARGET_POSITION[2],
        reference_frame=world.root,
    )
    location = VisibilityLocation(target_pose=target, context=context_of(extensions))

    for pose in islice(location.candidates(), POSES_CHECKED):
        heading = pose.rotation_matrix.to_np()[:2, 0]
        offset = target.position.to_np()[:2] - pose.position.to_np()[:2]
        np.testing.assert_allclose(heading, offset / np.linalg.norm(offset), atol=1e-6)


# %% the seed a costmap location samples with


def test_a_costmap_location_samples_with_the_seed_of_its_plan(single_robot_world):
    """
    A location sampled for a plan draws its candidates with the plan's seed, so a run
    repeats.
    """
    world, robot, extensions = single_robot_world
    sampling_seed = SAMPLING_SEED + 1
    target = Pose3Dimensional.from_xyz_rpy(
        x=REACHABILITY_TARGET_POSITION[0],
        y=REACHABILITY_TARGET_POSITION[1],
        z=REACHABILITY_TARGET_POSITION[2],
        reference_frame=world.root,
    )
    location = VisibilityLocation(
        target_pose=target,
        context=context_of(with_grounding(extensions, sampling_seed=sampling_seed)),
        number_of_samples=5,
    )

    sampled = [pose.position.to_np() for pose in location.candidates()]

    expected = [
        pose.position.to_np()
        for pose in location.costmap().sample(
            number_of_samples=location.number_of_samples, seed=sampling_seed
        )
    ]
    np.testing.assert_array_equal(sampled, expected)


def test_a_plan_without_a_seed_of_its_own_samples_the_same_candidates_every_run(
    single_robot_world,
):
    """
    A plan that sets no seed still repeats, so a run that found a standing pose once
    finds it again.
    """
    world, robot, extensions = single_robot_world
    target = Pose3Dimensional.from_xyz_rpy(
        x=REACHABILITY_TARGET_POSITION[0],
        y=REACHABILITY_TARGET_POSITION[1],
        z=REACHABILITY_TARGET_POSITION[2],
        reference_frame=world.root,
    )
    context = context_of([RobotAccess(robot=robot), StatementGrounding()])

    runs = [
        [
            pose.position.to_np()
            for pose in VisibilityLocation(
                target_pose=target, context=context, number_of_samples=5
            ).candidates()
        ]
        for _ in range(2)
    ]

    np.testing.assert_array_equal(runs[0], runs[1])
