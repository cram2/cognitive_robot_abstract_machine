"""
Integration tests of Giskard controlling the PR2.
"""

from __future__ import division

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import timedelta
from time import sleep

import numpy as np
import pytest

from giskardpy.middleware.ros2.robot_interface_config import (
    StandAloneRobotInterfaceConfig,
)
from giskardpy.middleware.ros2.server_config import GiskardServerConfig
from giskardpy.middleware.ros2.giskard import Giskard
from giskardpy.middleware.ros2.giskard_tester import GiskardTester
from cramph.data_types import Framework
from cramph.exceptions import EmptyStatechartError, StatechartRunCancelledError
from giskardpy.motion_statechart.graph_node import EndMotion
from cramph.monitors import CountSeconds
from cramph.statechart import Statechart
from giskardpy.motion_statechart.monitors.monitors import LocalMinimumReached
from giskardpy.motion_statechart.tasks.cartesian_tasks import (
    CartesianPose,
    CartesianPosition,
)
from giskardpy.motion_statechart.tasks.collision_avoidance import (
    ExternalCollisionAvoidance,
    LinearBufferZoneScaling,
    UpdateTemporaryCollisionRules,
)
from semantic_digital_twin.collision_checking.collision_detector import ClosestPoints
from semantic_digital_twin.collision_checking.collision_rules import (
    AvoidCollisionBetweenGroups,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_entity import Body
from giskardpy.motion_statechart.tasks.joint_tasks import (
    JointPositionList,
    JointState,
)
from giskardpy.qp.qp_controller_config import QPControllerConfig
from giskardpy.middleware.ros2.exceptions import WorldModelModifiedDuringMotionError
from krrood.symbolic_math import symbolic_math as sm
from semantic_digital_twin.robots.pr2 import PR2Joint
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Point3Dimensional,
)
from semantic_digital_twin.world_description.connections import ScrewAxisConnection
from semantic_digital_twin.world_description.world_entity import (
    KinematicStructureEntity,
)

from ...krrood_synchronization_test.dataset.waiting import wait_until
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.specifications.worlds import WorldSpecification
from semantic_digital_twin.specifications.robots import RobotSpecification
from semantic_digital_twin.world_description.kinematic_chain import KinematicChain


@dataclass(kw_only=True)
class PR2Tester(GiskardTester):
    better_pose_left = {
        PR2Joint.LEFT_SHOULDER_PAN: 1.9652,
        PR2Joint.LEFT_SHOULDER_LIFT: -0.26499,
        PR2Joint.LEFT_UPPER_ARM_ROLL: 1.3837,
        PR2Joint.LEFT_ELBOW_FLEX: -2.12,
        PR2Joint.LEFT_FOREARM_ROLL: 16.99,
        PR2Joint.LEFT_WRIST_FLEX: -0.10001,
        PR2Joint.LEFT_WRIST_ROLL: 0,
    }

    right_tip: KinematicStructureEntity = field(init=False)
    base_footprint: KinematicStructureEntity = field(init=False)
    map: KinematicStructureEntity = field(init=False)

    def __post_init__(self):
        super().__post_init__()
        self.right_tip = self.client_world.get_kinematic_structure_entity_by_name(
            name="r_gripper_tool_frame"
        )
        self.base_footprint = self.client_world.get_kinematic_structure_entity_by_name(
            name="base_footprint"
        )
        self.map = self.client_world.get_kinematic_structure_entity_by_name(name="map")

    def setup_giskard(self) -> Giskard:
        return Giskard(
            world_source=WorldSpecification(
                robots=[
                    RobotSpecification.specify_real_robot(semantic_annotation_type=PR2)
                ]
            ),
            robot_interface_config=StandAloneRobotInterfaceConfig(),
            server_config=GiskardServerConfig(),
            publishes_visualization_markers=False,
            existing_tf_waiting_time=0,
            qp_controller_config=QPControllerConfig(
                target_frequency=20,
            ),
        )


@pytest.fixture()
def robot():
    c = PR2Tester()
    try:
        yield c
    finally:
        print("tear down")
        c.close()


@pytest.fixture()
def default_joint_state(default_pr2_pose: dict[str, float]) -> dict[str, float]:
    return default_pr2_pose


@pytest.fixture()
def pocky_pose_setup(giskard_factory, pocky_pr2_pose: dict[str, float]) -> PR2Tester:
    return giskard_factory(pocky_pr2_pose)


# %% motions through the action server


class TestJointGoals:
    """
    Moving the joints of the PR2 to goal positions.
    """

    def test_joint_goal(self, *, giskard: PR2Tester):
        js = {
            PR2Joint.TORSO_LIFT: 0.2999225173357618,
            PR2Joint.HEAD_PAN: 0.041880780651479044,
            PR2Joint.HEAD_TILT: -0.37,
            PR2Joint.RIGHT_UPPER_ARM_ROLL: -0.9487714747527726,
            PR2Joint.RIGHT_SHOULDER_PAN: -1.0047307505973626,
            PR2Joint.RIGHT_SHOULDER_LIFT: 0.48736790658811985,
            PR2Joint.RIGHT_FOREARM_ROLL: -14.895833882874182,
            PR2Joint.RIGHT_ELBOW_FLEX: -1.392377908925028,
            PR2Joint.RIGHT_WRIST_FLEX: -0.4548695149411013,
            PR2Joint.RIGHT_WRIST_ROLL: 0.11426798984097819,
            PR2Joint.LEFT_UPPER_ARM_ROLL: 1.7383062350263658,
            PR2Joint.LEFT_SHOULDER_PAN: 1.8799810286792007,
            PR2Joint.LEFT_SHOULDER_LIFT: 0.011627231224188975,
            PR2Joint.LEFT_FOREARM_ROLL: 312.67276414458695,
            PR2Joint.LEFT_ELBOW_FLEX: -2.0300928925694675,
            PR2Joint.LEFT_WRIST_FLEX: -0.1,
            PR2Joint.LEFT_WRIST_ROLL: -6.062015047706399,
        }
        statechart = Statechart(context=giskard.api.context)
        statechart.add_node(
            node=(
                joint_goal := JointPositionList(
                    goal_state=JointState.from_str_dict(
                        mapping=js, world=giskard.client_world
                    ),
                )
            )
        )
        statechart.add_node(node=EndMotion.when_true(node=joint_goal))
        giskard.api.compile(statechart=statechart)
        giskard.api.execute()
        sleep(0.1)
        for joint, goal in js.items():
            connection = giskard.client_world.get_connection_by_name(name=joint)
            actual = giskard.client_world.state[connection.dof.id].position
            if (
                isinstance(connection, ScrewAxisConnection)
                and connection.behaves_like_a_revolute_connection
            ) and not connection.dof.has_position_limits():
                assert sm.shortest_angular_distance(actual, goal).to_np()[0] < 0.01
            else:
                assert np.isclose(
                    actual,
                    goal,
                    atol=1e-2,
                ), f"expected {goal} got {actual} for {connection.name}"


class TestCartGoals:
    """
    Moving links of the PR2 to Cartesian goal poses.
    """

    def test_cart_goal_1eef(self, *, giskard: PR2Tester):
        """
        A pose goal of the PR2's right gripper runs through the ROS 2 interface.
        """
        tip_goal = HomogeneousTransformationMatrix3Dimensional.from_xyz_quaternion(
            pos_x=-0.2, reference_frame=giskard.right_tip
        )

        statechart = Statechart(context=giskard.api.context)
        statechart.add_node(
            node=(
                cart_goal := CartesianPose(
                    kinematic_chain=KinematicChain(
                        root=giskard.base_footprint, tip=giskard.right_tip
                    ),
                    goal_pose=tip_goal,
                )
            )
        )
        statechart.add_node(node=EndMotion.when_true(node=cart_goal))
        giskard.api.compile(statechart=statechart)
        giskard.api.execute()


# %% world synchronization


def test_bodies_added_relative_to_the_gripper_are_placed_there_on_the_server(
    pocky_pose_setup: PR2Tester,
) -> None:
    """
    Bodies placed relative to the gripper end up at the same place relative to it in the
    server's world, which needs that world to be in step with the robot's state.
    """
    r_tip = pocky_pose_setup.right_tip
    poses_relative_to_r_tip = {
        "box": HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=0.08, reference_frame=r_tip
        ),
        "b1": HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=0.2, reference_frame=r_tip
        ),
        "bl": HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=0.15, y=0.04, reference_frame=r_tip
        ),
        "br": HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=0.15, y=-0.04, reference_frame=r_tip
        ),
    }
    pocky_pose_setup.add_box_to_world(
        name="box",
        size=(0.2, 0.05, 0.05),
        parent_link=r_tip,
        pose=poses_relative_to_r_tip["box"],
    )
    pocky_pose_setup.add_box_to_world(
        name="b1", size=(0.01, 0.2, 0.2), pose=poses_relative_to_r_tip["b1"]
    )
    pocky_pose_setup.add_box_to_world(
        name="bl", size=(0.1, 0.01, 0.2), pose=poses_relative_to_r_tip["bl"]
    )
    pocky_pose_setup.add_box_to_world(
        name="br", size=(0.1, 0.01, 0.2), pose=poses_relative_to_r_tip["br"]
    )

    server_world = pocky_pose_setup.world
    server_r_tip = server_world.get_kinematic_structure_entity_by_name(
        name="r_gripper_tool_frame"
    )
    for name, pose in poses_relative_to_r_tip.items():
        body = server_world.get_kinematic_structure_entity_by_name(name=name)
        r_tip_T_body = server_world.compute_forward_kinematics(
            root=server_r_tip, tip=body
        )
        assert np.allclose(r_tip_T_body.position, pose.position, atol=1e-4)


# %% collision avoidance through the action server


def _closest_contact_with(*, world: World, body: Body) -> ClosestPoints:
    """
    :param world: A world holding the PR2 and `body`.
    :param body: The body whose contact with the robot is measured.
    :return: The closest contact between any body of the robot and `body`.
    """
    robot = world.get_semantic_annotations_by_type(semantic_annotation_type=PR2)[0]
    world.collision_manager.put_temporary_rules_in_force(
        rules=[
            AvoidCollisionBetweenGroups(
                buffer_zone_distance=1.0,
                violated_distance=0.0,
                body_group_a=robot.bodies_with_collision,
                body_group_b=[body],
            )
        ]
    )
    contacts = world.collision_manager.compute_collisions().contacts
    return min(
        (contact for contact in contacts if body in (contact.body_a, contact.body_b)),
        key=lambda contact: contact.distance,
    )


def test_buffer_zone_scaling_sent_to_the_server_shrinks_the_buffer_zone_near_the_goal(
    pocky_pose_setup: PR2Tester,
) -> None:
    """
    A scaled collision avoidance goal whose goal point lies in a body the client added
    reaches the server, which resolves that body in its own world and lets the gripper
    come closer to it than the configured buffer zone.
    """
    giskard = pocky_pose_setup
    giskard.add_box_to_world(
        name="wall",
        size=(0.1, 0.4, 0.4),
        pose=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=0.3, reference_frame=giskard.right_tip
        ),
    )
    world = giskard.client_world
    wall = world.get_kinematic_structure_entity_by_name(name="wall")
    robot = world.get_semantic_annotations_by_type(semantic_annotation_type=PR2)[0]
    scaling = LinearBufferZoneScaling(
        goal_point=Point3Dimensional(reference_frame=wall), full_scale_goal_distance=0.5
    )
    buffer_zone_distance = 0.1
    statechart = Statechart(context=giskard.api.context)
    statechart.add_nodes(
        nodes=[
            UpdateTemporaryCollisionRules(
                temporary_rules=[
                    AvoidCollisionBetweenGroups(
                        buffer_zone_distance=buffer_zone_distance,
                        violated_distance=0.0,
                        body_group_a=robot.bodies_with_collision,
                        body_group_b=[wall],
                    )
                ]
            ),
            CartesianPosition(
                kinematic_chain=KinematicChain(
                    root=giskard.base_footprint, tip=giskard.right_tip
                ),
                goal_point=scaling.goal_point,
            ),
            ExternalCollisionAvoidance(robot=robot, buffer_zone_scaling=scaling),
            local_minimum := LocalMinimumReached(),
        ]
    )
    statechart.add_node(node=EndMotion.when_true(node=local_minimum))
    giskard.api.compile(statechart=statechart)

    giskard.api.execute()
    giskard.wait_for_cycles()

    contact = _closest_contact_with(world=world, body=wall)
    factor = scaling.scale_factor(
        world=world,
        root_P_contact_point=Point3Dimensional.from_iterable(
            data=contact.root_P_point_on_body_a[:3], reference_frame=world.root
        ),
    ).evaluate()[0]
    assert 0 < contact.distance < buffer_zone_distance / 2
    assert contact.distance == pytest.approx(factor * buffer_zone_distance, abs=5e-3)


# %% action server events


class TestRunEvents:
    """
    How a run with Giskard ends when its statechart cannot be run to its end, or is
    stopped before.
    """

    def test_wrong_params1(self, *, giskard: PR2Tester) -> None:
        statechart = Statechart(context=giskard.api.context)
        statechart.add_node(
            node=(
                joint_goal := JointPositionList(
                    goal_state=HomogeneousTransformationMatrix3Dimensional(),
                )
            )
        )
        statechart.add_node(node=EndMotion.when_true(node=joint_goal))
        with pytest.raises(AttributeError):
            giskard.api.compile(statechart=statechart)
            giskard.api.execute()

        statechart = Statechart(context=giskard.api.context)
        statechart.add_node(
            node=(
                joint_goal := JointPositionList(
                    goal_state=JointState.from_str_dict(
                        mapping=giskard.better_pose_left, world=giskard.client_world
                    ),
                )
            )
        )
        statechart.add_node(node=EndMotion.when_true(node=joint_goal))
        giskard.api.compile(statechart=statechart)
        giskard.api.execute()

    def test_a_cancelled_run_lets_the_next_one_run(self, *, giskard: PR2Tester) -> None:
        """
        A run cancelled while its motion goes on frees Giskard for the next one.
        """
        statechart = Statechart(context=giskard.api.context)
        statechart.add_node(
            node=CartesianPose(
                kinematic_chain=KinematicChain(
                    root=giskard.map, tip=giskard.base_footprint
                ),
                goal_pose=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=100, reference_frame=giskard.base_footprint
                ),
            )
        )
        giskard.api.compile(statechart=statechart)
        with ThreadPoolExecutor(max_workers=1) as pool:
            run = pool.submit(giskard.api.execute)
            assert wait_until(condition=lambda: giskard.giskard.motion_server.is_busy)
            giskard.api.initiator.cancel()
            assert type(run.exception(timeout=30)) is StatechartRunCancelledError

        statechart = Statechart(context=giskard.api.context)
        statechart.add_node(
            node=(
                cart_goal := CartesianPose(
                    kinematic_chain=KinematicChain(
                        root=giskard.map, tip=giskard.base_footprint
                    ),
                    goal_pose=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                        y=1, reference_frame=giskard.base_footprint
                    ),
                )
            )
        )
        statechart.add_node(node=EndMotion.when_true(node=cart_goal))
        giskard.api.compile(statechart=statechart)

        giskard.api.execute()

        assert statechart.is_ended()

    def test_a_cancelled_run_stops_the_motion(self, *, giskard: PR2Tester) -> None:
        """
        Cancelling a run ends it with a :class:`StatechartRunCancelledError`, and
        Giskard takes part in no run any more.
        """
        statechart = Statechart(context=giskard.api.context)
        statechart.add_node(
            node=CartesianPose(
                kinematic_chain=KinematicChain(
                    root=giskard.map, tip=giskard.base_footprint
                ),
                goal_pose=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=0.5, reference_frame=giskard.base_footprint
                ),
            )
        )
        giskard.api.compile(statechart=statechart)

        with ThreadPoolExecutor(max_workers=1) as pool:
            run = pool.submit(giskard.api.execute)
            assert wait_until(condition=lambda: giskard.giskard.motion_server.is_busy)
            giskard.api.initiator.cancel()

            assert type(run.exception(timeout=30)) is StatechartRunCancelledError
        assert wait_until(
            condition=lambda: not giskard.giskard.motion_server.is_busy,
            timeout=timedelta(seconds=30),
        )

    def test_a_run_whose_client_stops_announcing_itself_is_stopped(
        self, *, giskard: PR2Tester
    ) -> None:
        """
        Nobody is waiting for a motion whose client died, so Giskard stops it instead of
        driving it to its end.

        The motion ends by itself after a while, so that a client that is not noticed
        leaving fails this test instead of keeping the run going forever.
        """
        statechart = Statechart(context=giskard.api.context)
        statechart.add_node(
            node=CartesianPose(
                kinematic_chain=KinematicChain(
                    root=giskard.map, tip=giskard.base_footprint
                ),
                goal_pose=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=0.5, reference_frame=giskard.base_footprint
                ),
            )
        )
        statechart.add_node(
            node=(
                give_up := CountSeconds(
                    seconds=30, ticking_framework=Framework.GISKARDPY
                )
            )
        )
        statechart.add_node(node=EndMotion.when_true(node=give_up))
        giskard.api.compile(statechart=statechart)
        client_presence = giskard.api.initiator.presence

        with ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(giskard.api.execute)
            assert wait_until(condition=lambda: giskard.giskard.motion_server.is_busy)

            client_presence.stop()

            assert wait_until(
                condition=lambda: not giskard.giskard.motion_server.is_busy,
                timeout=timedelta(seconds=25),
            )

    def test_an_empty_statechart_is_rejected(self, *, giskard: PR2Tester) -> None:
        with pytest.raises(EmptyStatechartError):
            giskard.api.compile(statechart=Statechart(context=giskard.api.context))

    def test_world_model_modification_terminates_the_motion(
        self, *, giskard: PR2Tester
    ) -> None:
        """
        The running motion was compiled against the structure of the world, so a body
        added by another process ends it instead of being applied underneath it.
        """
        statechart = Statechart(context=giskard.api.context)
        statechart.add_node(
            node=CartesianPose(
                kinematic_chain=KinematicChain(
                    root=giskard.map, tip=giskard.base_footprint
                ),
                goal_pose=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=0.5, reference_frame=giskard.base_footprint
                ),
            )
        )

        giskard.api.compile(statechart=statechart)

        with ThreadPoolExecutor(max_workers=1) as pool:
            run = pool.submit(giskard.api.execute)
            assert wait_until(condition=lambda: giskard.giskard.motion_server.is_busy)
            sleep(1)

            giskard.add_box_to_world(
                name="box",
                size=(0.05, 0.01, 0.15),
                pose=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    z=0.06, reference_frame=giskard.right_tip
                ),
                parent_link=giskard.right_tip,
            )

            assert (
                type(run.exception(timeout=30)) is WorldModelModifiedDuringMotionError
            )
        sleep(1)

        # the modification is applied once the motion is over
        assert giskard.client_world.get_kinematic_structure_entity_by_name(name="box")
        assert giskard.giskard.executor.context.world.get_kinematic_structure_entity_by_name(
            name="box"
        )
