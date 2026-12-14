"""
Coverage for the perception sources and for writing their detections into the world.

The sim and the real robot run the same plan; only the source of the detections differs.
These tests pin that seam: that the right source is chosen for an execution type, that
each source reports the same :class:`~coraplex.perception.Detection` shape, and that
applying a detection moves the annotated body.
"""

from __future__ import annotations

from krrood.patterns.called_positionally import called_positionally
import inspect
import json
import threading
from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import pytest
import rclpy
from coraplex.robot_plans.actions.core.exceptions import DetectionTargetMissing
from rclpy.action import ActionServer
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node

from coraplex.datastructures.enums import (
    DetectionTechnique,
    PerceptionSource,
)
from coraplex.exceptions import (
    AmbiguousDetection,
    MotionDidNotFinish,
    PerceivedObjectNotInWorld,
    PerceptionSourceUnavailable,
    UnidentifiedDetections,
)
from coraplex.perception import PerceptionTask
from coraplex.perception import (
    ROBOKUDO_QUERY_ACTION_NAME,
    Detection,
    PerceptionInterface,
    PerceptionQuery,
    RoboKudoPerception,
    WorldPerception,
)
from coraplex.robot_plans.actions.core.misc import DetectAction
from coraplex.robot_plans.actions.core.pick_up import PickUpAction
from cramph.composites import TryInOrder
from cramph.context import StatechartContext
from cramph.data_types import LifeCycleValue, ObservationStateValue
from cramph.exceptions import NodesMissingContextExtensionsError
from cramph.statechart import Statechart
from giskardpy.motion_control import MotionControl
from giskardpy.motion_statechart.graph_node import EndMotion, MotionStatechartNode
from giskardpy.motion_statechart.ros_context import RosContextExtension
from giskardpy.motion_statechart.tasks.cartesian_tasks import (
    CartesianPose,
    CartesianPosition,
)
from krrood.adapters.json_serializer import from_json, to_json
from semantic_digital_twin.adapters.world_entity_kwargs_tracker import (
    WorldEntityWithIDKwargsTracker,
)
from semantic_digital_twin.semantic_annotations.semantic_annotations import Bowl, Milk
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Point3Dimensional,
)
from krrood_spatial_math.spatial_types import Pose3Dimensional
from semantic_digital_twin.world import World
from .conftest import motion_nodes_in_physics_of, motion_nodes_of
from ..plan_running import robot_executor, statechart_of
from ..plan_running import run_plan
from semantic_digital_twin.world_description.kinematic_chain import KinematicChain

PERCEIVED_MILK_POSITION = (2.6, 2.2, 1.05)
"""
Where the perception sources in these tests claim to have seen the milk.

Offset from where the fixture spawns it (2.37, 2.0, 1.05) so that a body which did not
move fails the assertions.
"""

# %% a body described by more than one annotation


@dataclass(eq=False, kw_only=True)
class SpecializedMilk(Milk):
    """
    A milk annotation narrower than :class:`Milk` itself.

    A query for the base type answers with both, which is how one body comes to carry
    several annotations of the queried type.
    """


# %% choosing a source


@pytest.mark.parametrize(
    "source_kind, expected_source",
    [
        (PerceptionSource.WORLD_MODEL, WorldPerception),
        (PerceptionSource.ROBOKUDO, RoboKudoPerception),
    ],
)
def test_each_kind_of_perception_source_answers_through_its_own_interface(
    source_kind, expected_source
) -> None:
    """
    The plan does not change between sim and real; the kind of source alone decides
    where detections come from.
    """
    source = PerceptionInterface.from_source(source=source_kind, ros_node=None)

    assert type(source) is expected_source


# %% applying detections


def test_detection_moves_the_annotated_body_to_the_perceived_pose(
    pr2_apartment_context,
):
    """
    Applying a detection is what makes perception load-bearing: the body ends up where
    the source saw it, not where it was spawned.
    """
    world, view, extensions = pr2_apartment_context
    milk_body = world.get_body_by_name(name="milk.stl")
    perceived_pose = Pose3Dimensional.from_xyz_rpy(
        x=PERCEIVED_MILK_POSITION[0],
        y=PERCEIVED_MILK_POSITION[1],
        z=PERCEIVED_MILK_POSITION[2],
        reference_frame=world.root,
    )

    annotations = Detection(semantic_annotation=Milk, pose=perceived_pose).apply_to(
        world=world
    )

    assert annotations == world.get_semantic_annotations_by_type(
        semantic_annotation_type=Milk
    )
    np.testing.assert_allclose(
        milk_body.global_pose.position.to_np().flatten()[:3],
        PERCEIVED_MILK_POSITION,
        atol=1e-9,
    )


def test_detection_of_an_object_the_world_does_not_hold_is_rejected(
    pr2_apartment_context,
):
    """
    An annotation with nothing behind it in the world has no body to write a pose to, so
    it must not pass silently.
    """
    world, view, extensions = pr2_apartment_context

    with pytest.raises(PerceivedObjectNotInWorld):
        Detection(
            semantic_annotation=Bowl,
            pose=Pose3Dimensional(reference_frame=world.root),
        ).apply_to(world=world)


def test_detection_matching_several_bodies_is_rejected(pr2_apartment_context):
    """
    With the annotation on two different bodies there is no way to tell which one was
    seen, so the ambiguity is reported instead of guessed away.
    """
    world, view, extensions = pr2_apartment_context
    with world.modify_world():
        world.add_semantic_annotation(
            semantic_annotation=Milk(root=world.get_body_by_name(name="spoon.stl"))
        )

    with pytest.raises(AmbiguousDetection):
        Detection(
            semantic_annotation=Milk, pose=Pose3Dimensional(reference_frame=world.root)
        ).apply_to(world=world)


def test_several_annotations_on_one_body_are_not_ambiguous(pr2_apartment_context):
    """
    Two annotations describing the same body name one object, so the detection applies
    to both rather than being rejected.
    """
    world, view, extensions = pr2_apartment_context
    milk_body = world.get_body_by_name(name="milk.stl")
    with world.modify_world():
        world.add_semantic_annotation(semantic_annotation=Milk(root=milk_body))
    perceived_pose = Pose3Dimensional.from_xyz_rpy(
        x=PERCEIVED_MILK_POSITION[0],
        y=PERCEIVED_MILK_POSITION[1],
        z=PERCEIVED_MILK_POSITION[2],
        reference_frame=world.root,
    )

    annotations = Detection(semantic_annotation=Milk, pose=perceived_pose).apply_to(
        world=world
    )

    assert len(annotations) == 2
    assert {annotation.root for annotation in annotations} == {milk_body}
    np.testing.assert_allclose(
        milk_body.global_pose.position.to_np().flatten()[:3],
        PERCEIVED_MILK_POSITION,
        atol=1e-9,
    )


def test_an_upside_down_detection_is_flipped_without_moving_the_body(
    pr2_apartment_context,
):
    """
    An object reported upside down is turned back z up before it is written.

    That correction is a rotation, so the body still ends up at the reported position.
    """
    world, view, extensions = pr2_apartment_context
    milk_body = world.get_body_by_name(name="milk.stl")
    upside_down_pose = Pose3Dimensional.from_xyz_rpy(
        x=PERCEIVED_MILK_POSITION[0],
        y=PERCEIVED_MILK_POSITION[1],
        z=PERCEIVED_MILK_POSITION[2],
        roll=np.pi,
        reference_frame=world.root,
    )

    Detection(semantic_annotation=Milk, pose=upside_down_pose).apply_to(world=world)

    np.testing.assert_allclose(
        milk_body.global_pose.position.to_np().flatten()[:3],
        PERCEIVED_MILK_POSITION,
        atol=1e-9,
    )
    assert milk_body.global_pose.rotation_matrix.z_vector().to_np().flatten()[2] > 0


# %% distrusting a source's orientation


def test_untrusted_orientation_still_moves_the_body_to_the_perceived_position(
    pr2_apartment_context,
):
    """
    With ``trust_orientation=False``, the position still comes from the detection: only
    the orientation is left alone.
    """
    world, view, extensions = pr2_apartment_context
    milk_body = world.get_body_by_name(name="milk.stl")
    perceived_pose = Pose3Dimensional.from_xyz_rpy(
        x=PERCEIVED_MILK_POSITION[0],
        y=PERCEIVED_MILK_POSITION[1],
        z=PERCEIVED_MILK_POSITION[2],
        yaw=np.pi / 2,
        reference_frame=world.root,
    )

    Detection(semantic_annotation=Milk, pose=perceived_pose).apply_to(
        world=world, trust_orientation=False
    )

    np.testing.assert_allclose(
        milk_body.global_pose.position.to_np().flatten()[:3],
        PERCEIVED_MILK_POSITION,
        atol=1e-9,
    )


def test_untrusted_orientation_keeps_the_bodys_existing_orientation(
    pr2_apartment_context,
):
    """
    The detected rotation (a 90 degree yaw here) must not reach the body: it keeps
    whatever rotation it already had before the detection was applied.
    """
    world, view, extensions = pr2_apartment_context
    milk_body = world.get_body_by_name(name="milk.stl")
    orientation_before_detection = (
        milk_body.parent_connection.origin.rotation_matrix.to_np()
    )
    perceived_pose = Pose3Dimensional.from_xyz_rpy(
        x=PERCEIVED_MILK_POSITION[0],
        y=PERCEIVED_MILK_POSITION[1],
        z=PERCEIVED_MILK_POSITION[2],
        yaw=np.pi / 2,
        reference_frame=world.root,
    )

    Detection(semantic_annotation=Milk, pose=perceived_pose).apply_to(
        world=world, trust_orientation=False
    )

    np.testing.assert_allclose(
        milk_body.parent_connection.origin.rotation_matrix.to_np(),
        orientation_before_detection,
        atol=1e-9,
    )


def test_trusting_orientation_is_the_default():
    """
    Existing callers of ``apply_to`` must keep getting the detected orientation applied
    unless they explicitly opt out.
    """
    assert (
        inspect.signature(Detection.apply_to).parameters["trust_orientation"].default
        is True
    )


# %% reading detections out of the world


def test_world_perception_reports_the_pose_the_world_holds(
    pr2_apartment_context, whole_scene_region
):
    """
    The simulated source stands in for a perfect sensor, so its detection must match the
    body's current pose rather than any stored or spawned value.
    """
    world, view, extensions = pr2_apartment_context
    milk_body = world.get_body_by_name(name="milk.stl")
    milk_body.parent_connection.origin = (
        HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=PERCEIVED_MILK_POSITION[0],
            y=PERCEIVED_MILK_POSITION[1],
            z=PERCEIVED_MILK_POSITION[2],
            reference_frame=world.root,
        )
    )
    query = PerceptionQuery(
        semantic_annotation=Milk, region=whole_scene_region, robot=view, world=world
    )

    detection = WorldPerception().detect(query=query)

    assert detection.semantic_annotation is Milk
    np.testing.assert_allclose(
        detection.pose.position.to_np().flatten()[:3],
        milk_body.global_pose.position.to_np().flatten()[:3],
        atol=1e-9,
    )


def test_a_body_carrying_several_annotations_is_reported_once(
    pr2_apartment_context, whole_scene_region
):
    """
    Two annotations describing the same body name one object, so the world answers with
    that object once rather than with a candidate per annotation.
    """
    world, view, extensions = pr2_apartment_context
    milk_body = world.get_body_by_name(name="milk.stl")
    with world.modify_world():
        world.add_semantic_annotation(
            semantic_annotation=SpecializedMilk(root=milk_body)
        )
    query = PerceptionQuery(
        semantic_annotation=Milk, region=whole_scene_region, robot=view, world=world
    )

    assert query.from_world() == [milk_body]

    detection = WorldPerception().detect(query=query)

    assert detection.semantic_annotation is Milk


def test_world_perception_follows_the_robots_head(
    pr2_apartment_context, whole_scene_region
):
    """
    The simulated source answers from the robot's camera, so turning the head away from
    a body has to take it out of the answer.
    """
    world, view, extensions = pr2_apartment_context
    milk_body = world.get_body_by_name(name="milk.stl")
    query = PerceptionQuery(
        semantic_annotation=Milk, region=whole_scene_region, robot=view, world=world
    )

    assert query.from_world() == [milk_body]

    head_pan = world.get_degree_of_freedom_by_name(name="head_pan_joint")
    world.state[head_pan.id].position = np.pi
    world.notify_state_change()

    assert query.from_world() == []


def test_world_perception_reports_nothing_outside_the_queried_region(
    pr2_apartment_context, empty_region
):
    """
    The region is part of the question, so a body outside it is not an answer.
    """
    world, view, extensions = pr2_apartment_context
    query = PerceptionQuery(
        semantic_annotation=Milk, region=empty_region, robot=view, world=world
    )

    assert WorldPerception().detect(query=query) is None


@dataclass(kw_only=True)
class PerceptionReportingCandidates(PerceptionInterface):
    """
    A source that sees the same candidates whatever it is asked.
    """

    candidates: list[Detection]
    """
    What the source reports for every query.
    """

    def look_for(self, *, query: PerceptionQuery) -> list[Detection]:
        return self.candidates


def test_ambiguity_is_reported_with_the_number_of_candidates(
    pr2_apartment_context, whole_scene_region
):
    """
    What a source refuses to choose between is the candidates it saw, so that is the
    number the failure carries, whatever else the world holds.
    """
    world, view, extensions = pr2_apartment_context
    query = PerceptionQuery(
        semantic_annotation=Milk, region=whole_scene_region, robot=view, world=world
    )
    candidates = [
        Detection(semantic_annotation=Milk, pose=world.root.global_pose),
        Detection(semantic_annotation=Milk, pose=world.root.global_pose),
    ]

    with pytest.raises(UnidentifiedDetections) as raised:
        PerceptionReportingCandidates(candidates=candidates).detect(
            query=query, accept_first_if_multiple=False
        )

    assert raised.value.candidate_count == len(candidates)


def test_accepting_the_first_candidate_answers_with_one_detection(
    pr2_apartment_context, whole_scene_region
):
    """
    A caller that has said it may take any of the candidates gets a single detection
    instead of the ambiguity failure.
    """
    world, view, extensions = pr2_apartment_context
    query = PerceptionQuery(
        semantic_annotation=Milk, region=whole_scene_region, robot=view, world=world
    )
    first = Detection(semantic_annotation=Milk, pose=world.root.global_pose)
    candidates = [
        first,
        Detection(semantic_annotation=Milk, pose=world.root.global_pose),
    ]

    assert (
        PerceptionReportingCandidates(candidates=candidates).detect(
            query=query, accept_first_if_multiple=True
        )
        is first
    )


# %% perception correcting a grasp


def test_detection_corrects_a_grasp_planned_before_it(pr2_apartment_context):
    """
    What the whole seam is for: the plan is expanded (and the grasp planned) against
    whatever pose the world happened to hold, and the detection that runs afterwards
    moves the grasp with the object. The lift starts from wherever the hand closed, so
    it is not aimed at the object and is left out.

    Without this, a wrong prior in the world silently aims the reach at empty space.
    """
    world, view, extensions = pr2_apartment_context
    milk = world.get_semantic_annotations_by_type(semantic_annotation_type=Milk)[0]
    milk_body = milk.root
    wrong_prior = (1.0, 1.0, 1.0)
    milk_body.parent_connection.origin = (
        HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=wrong_prior[0],
            y=wrong_prior[1],
            z=wrong_prior[2],
            reference_frame=world.root,
        )
    )

    plan = PickUpAction(
        grasp_candidate=milk.grasp_candidates()[0],
        arm=view.right_arm,
    )
    *targets, _lift = [
        node.goal_pose
        for node in motion_nodes_of(plan, extensions)
        if isinstance(node, CartesianPose)
    ]

    tool_P_grasp = (
        view.right_arm.end_effector.tool_P_grasp_when_closed.to_np().flatten()[:3]
    )

    def distances_to(position) -> list[float]:
        """
        How far each motion puts the point the fingers meet at from a position: that is
        the point a goal is aimed at, not the tool frame.
        """
        distances = []
        for target in targets:
            root_T_tool = world.transform(
                spatial_object=target, target_frame=world.root
            ).to_np()
            fingers = root_T_tool[:3, :3] @ tool_P_grasp + root_T_tool[:3, 3]
            distances.append(float(np.linalg.norm(fingers - np.array(position))))
        return distances

    # Planned against the wrong prior, one motion sits exactly on the believed object.
    assert min(distances_to(wrong_prior)) < 1e-9
    assert min(distances_to(PERCEIVED_MILK_POSITION)) > 1.0

    Detection(
        semantic_annotation=Milk,
        pose=Pose3Dimensional.from_xyz_rpy(
            x=PERCEIVED_MILK_POSITION[0],
            y=PERCEIVED_MILK_POSITION[1],
            z=PERCEIVED_MILK_POSITION[2],
            reference_frame=world.root,
        ),
    ).apply_to(world=world)

    assert min(distances_to(PERCEIVED_MILK_POSITION)) < 1e-9


# %% reading detections off the robokudo action


@dataclass(kw_only=True)
class ReportedObject:
    """
    One object a stand-in perception pipeline claims to have seen.
    """

    class_label: str
    """
    Label to report it under; empty for a pipeline that localizes without recognizing.
    """

    position: tuple[float, float, float]
    """
    Where to report it.
    """


class RecordedQueryServer:
    """
    Action server answering every perception query with a fixed set of object
    designators.

    Stands in for a running perception pipeline so the conversion from its message
    format into a :class:`~coraplex.perception.Detection` is exercised without one, and
    so the cases a real pipeline produces — nothing found, several candidates, no class
    label — can each be reproduced.
    """

    def __init__(
        self, node_name: str, action_name: str, reports: list[ReportedObject]
    ) -> None:
        from robokudo_msgs.action import Query

        self.reports = reports
        self.received_types = []
        self.node = rclpy.create_node(node_name)
        self.server = ActionServer(self.node, Query, action_name, self.execute_callback)
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.node)
        self.thread = threading.Thread(
            target=self.executor.spin, daemon=True, name=node_name
        )
        self.thread.start()

    @called_positionally
    def execute_callback(self, goal_handle):
        from geometry_msgs.msg import PoseStamped
        from robokudo_msgs.action import Query
        from robokudo_msgs.msg import ObjectDesignator
        from std_msgs.msg import Header

        self.received_types.append(goal_handle.request.obj.type)
        goal_handle.succeed()

        designators = []
        for report in self.reports:
            pose_stamped = PoseStamped(header=Header(frame_id="map"))
            (
                pose_stamped.pose.position.x,
                pose_stamped.pose.position.y,
                pose_stamped.pose.position.z,
            ) = report.position
            pose_stamped.pose.orientation.w = 1.0
            designators.append(
                ObjectDesignator(type=report.class_label, pose=[pose_stamped])
            )
        return Query.Result(res=designators)

    def stop(self):
        self.server.destroy()
        self.executor.shutdown()
        self.thread.join(timeout=2.0)
        self.node.destroy_node()


@pytest.fixture
def robokudo_query_server(rclpy_node):
    """
    A stand-in perception pipeline serving the query action on its own node.
    """
    pytest.importorskip("robokudo_msgs")
    server = RecordedQueryServer(
        node_name="robokudo_stand_in",
        action_name="robokudo/query",
        reports=[ReportedObject(class_label="Milk", position=PERCEIVED_MILK_POSITION)],
    )
    yield server
    server.stop()


@pytest.fixture
def query_server_reporting(rclpy_node):
    """
    Start a stand-in pipeline reporting whatever a test asks it to.
    """
    pytest.importorskip("robokudo_msgs")
    started = []

    def start(reports: list[ReportedObject]) -> RecordedQueryServer:
        server = RecordedQueryServer(
            node_name="robokudo_stand_in",
            action_name="robokudo/query",
            reports=reports,
        )
        started.append(server)
        return server

    yield start
    for server in started:
        server.stop()


def test_robokudo_detection_is_named_and_placed_by_the_pipeline(
    pr2_apartment_context, whole_scene_region, rclpy_node, robokudo_query_server
):
    """
    The real source is asked for the queried annotation and contributes the pose;
    everything downstream treats its detection the same as a simulated one.
    """
    world, view, extensions = pr2_apartment_context
    query = PerceptionQuery(
        semantic_annotation=Milk, region=whole_scene_region, robot=view, world=world
    )

    detection = RoboKudoPerception(ros_node=rclpy_node).detect(query=query)

    assert robokudo_query_server.received_types == ["milk"]
    assert detection.semantic_annotation is Milk
    np.testing.assert_allclose(
        detection.pose.position.to_np().flatten()[:3],
        PERCEIVED_MILK_POSITION,
        atol=1e-9,
    )


def test_robokudo_detection_moves_the_body_in_the_world(
    pr2_apartment_context, whole_scene_region, rclpy_node, robokudo_query_server
):
    """
    End to end for the real path: what the pipeline reports is what the world ends up
    holding, which is what the grasp is later planned against.
    """
    world, view, extensions = pr2_apartment_context
    query = PerceptionQuery(
        semantic_annotation=Milk, region=whole_scene_region, robot=view, world=world
    )

    RoboKudoPerception(ros_node=rclpy_node).detect(query=query).apply_to(world=world)

    np.testing.assert_allclose(
        world.get_body_by_name(name="milk.stl")
        .global_pose.position.to_np()
        .flatten()[:3],
        PERCEIVED_MILK_POSITION,
        atol=1e-9,
    )


# %% pipelines that localize without recognizing


def test_untyped_detection_is_identified_from_the_query(
    pr2_apartment_context, whole_scene_region, rclpy_node, query_server_reporting
):
    """
    A pipeline of plane and cluster annotators reports where an object is but not what
    it is, so the annotation comes from what was asked for.
    """
    world, view, extensions = pr2_apartment_context
    query_server_reporting(
        [ReportedObject(class_label="", position=PERCEIVED_MILK_POSITION)]
    )
    query = PerceptionQuery(
        semantic_annotation=Milk, region=whole_scene_region, robot=view, world=world
    )

    detection = RoboKudoPerception(ros_node=rclpy_node).detect(query=query)

    assert detection.semantic_annotation is Milk
    np.testing.assert_allclose(
        detection.pose.position.to_np().flatten()[:3],
        PERCEIVED_MILK_POSITION,
        atol=1e-9,
    )


def test_pipeline_reporting_nothing_answers_without_a_detection(
    pr2_apartment_context, whole_scene_region, rclpy_node, query_server_reporting
):
    """
    An empty report is answered as "saw nothing", which the detection's task turns into
    a failure.
    """
    world, view, extensions = pr2_apartment_context
    query_server_reporting([])
    query = PerceptionQuery(
        semantic_annotation=Milk, region=whole_scene_region, robot=view, world=world
    )

    assert RoboKudoPerception(ros_node=rclpy_node).detect(query=query) is None


def test_several_untyped_candidates_are_not_guessed_between(
    pr2_apartment_context, whole_scene_region, rclpy_node, query_server_reporting
):
    """
    Without a class label there is nothing to tell two clusters apart, so the ambiguity
    is reported rather than resolved by picking one.
    """
    world, view, extensions = pr2_apartment_context
    query_server_reporting(
        [
            ReportedObject(class_label="", position=PERCEIVED_MILK_POSITION),
            ReportedObject(class_label="", position=(1.0, 1.0, 1.0)),
        ]
    )
    query = PerceptionQuery(
        semantic_annotation=Milk, region=whole_scene_region, robot=view, world=world
    )

    with pytest.raises(UnidentifiedDetections):
        RoboKudoPerception(ros_node=rclpy_node).detect(query=query)


def test_a_caller_that_accepts_any_candidate_gets_one_of_them(
    pr2_apartment_context, whole_scene_region, rclpy_node, query_server_reporting
):
    """
    Ambiguity is only refused for a caller that needs the right object; one that has
    said any of them will do is answered with the first the pipeline reported.
    """
    world, view, extensions = pr2_apartment_context
    query_server_reporting(
        [
            ReportedObject(class_label="", position=PERCEIVED_MILK_POSITION),
            ReportedObject(class_label="", position=(1.0, 1.0, 1.0)),
        ]
    )
    query = PerceptionQuery(
        semantic_annotation=Milk, region=whole_scene_region, robot=view, world=world
    )

    detection = RoboKudoPerception(ros_node=rclpy_node).detect(
        query=query, accept_first_if_multiple=True
    )

    assert detection.semantic_annotation is Milk
    np.testing.assert_allclose(
        detection.pose.position.to_np().flatten()[:3],
        PERCEIVED_MILK_POSITION,
        atol=1e-9,
    )


def test_labelled_candidates_are_narrowed_to_the_requested_type(
    pr2_apartment_context, whole_scene_region, rclpy_node, query_server_reporting
):
    """
    Once a classifying annotator is in the pipeline its labels are used to discard the
    objects that were not asked for, instead of reporting them as ambiguous.
    """
    world, view, extensions = pr2_apartment_context
    query_server_reporting(
        [
            ReportedObject(class_label="Milk", position=PERCEIVED_MILK_POSITION),
            ReportedObject(class_label="Spoon", position=(1.0, 1.0, 1.0)),
        ]
    )
    query = PerceptionQuery(
        semantic_annotation=Milk, region=whole_scene_region, robot=view, world=world
    )

    detection = RoboKudoPerception(ros_node=rclpy_node).detect(query=query)

    assert detection.semantic_annotation is Milk


# %% perception inside the motion chart


def build_perception_task(
    task: PerceptionTask, world: World, ros_node: Node
) -> Statechart:
    """
    Put a perception task through the build phase a motion state chart would give it.

    :param task: The task to build.
    :param world: The world the chart runs against.
    :param ros_node: Node the task reaches a real perception pipeline through.
    :return: The statechart holding the task, in the context it was built with.
    """
    context = StatechartContext(world=world)
    MotionControl().extend_context(context=context)
    context.add_extension(extension=RosContextExtension(ros_node=ros_node))
    statechart = Statechart(context=context)
    statechart.add_node(node=task)
    task.build()
    return statechart


def run_perception_task(task: PerceptionTask) -> None:
    """
    Start a built perception task and tick it once, as its chart does.

    :param task: The built task to run.
    """
    task.on_start()
    assert task.on_tick() == ObservationStateValue.TRUE


def test_perception_task_is_a_plain_statechart_node(
    pr2_apartment_context, whole_scene_region
) -> None:
    """
    Answering a query moves nothing, so the node adds no motion constraints and needs no
    motion control to be built.
    """
    world, view, extensions = pr2_apartment_context
    query = PerceptionQuery(
        semantic_annotation=Milk, region=whole_scene_region, robot=view, world=world
    )

    task = PerceptionTask(query=query, answered_by=PerceptionSource.WORLD_MODEL)

    assert not isinstance(task, MotionStatechartNode)


def test_perception_task_needs_ros_access(
    pr2_apartment_context, whole_scene_region
) -> None:
    world, view, extensions = pr2_apartment_context
    query = PerceptionQuery(
        semantic_annotation=Milk, region=whole_scene_region, robot=view, world=world
    )
    statechart = Statechart(context=StatechartContext(world=world))
    statechart.add_node(
        node=(
            task := PerceptionTask(
                query=query, answered_by=PerceptionSource.WORLD_MODEL
            )
        )
    )

    with pytest.raises(NodesMissingContextExtensionsError) as raised:
        statechart.compiler.compile()

    assert raised.value.nodes_by_missing_extension == {RosContextExtension: [task]}


def test_perception_task_moves_the_detected_body(
    pr2_apartment_context, whole_scene_region, rclpy_node, robokudo_query_server
):
    """
    Answering the query inside the chart has to be worth as much as answering it between
    charts: the body ends up where the pipeline saw it.
    """
    world, view, extensions = pr2_apartment_context
    query = PerceptionQuery(
        semantic_annotation=Milk, region=whole_scene_region, robot=view, world=world
    )
    task = PerceptionTask(query=query, answered_by=PerceptionSource.ROBOKUDO)

    build_perception_task(task, world, rclpy_node)
    run_perception_task(task)

    np.testing.assert_allclose(
        world.get_body_by_name(name="milk.stl")
        .global_pose.position.to_np()
        .flatten()[:3],
        PERCEIVED_MILK_POSITION,
        atol=1e-9,
    )


def test_a_source_that_sees_nothing_leaves_the_task_observing_false(
    pr2_apartment_context, empty_region, rclpy_node
) -> None:
    """
    Seeing nothing is an answer the plan can act on, so it has to reach the chart as a
    failed observation rather than as a raise that unwinds it.
    """
    world, view, extensions = pr2_apartment_context
    milk_body = world.get_body_by_name(name="milk.stl")
    spawned_pose = milk_body.global_pose.to_np()
    query = PerceptionQuery(
        semantic_annotation=Milk, region=empty_region, robot=view, world=world
    )
    task = PerceptionTask(query=query, answered_by=PerceptionSource.WORLD_MODEL)
    build_perception_task(task, world, rclpy_node)

    task.on_start()

    assert task.on_tick() == ObservationStateValue.FALSE
    np.testing.assert_allclose(milk_body.global_pose.to_np(), spawned_pose, atol=1e-9)


@dataclass(kw_only=True)
class UnanswerablePerception(PerceptionInterface):
    """
    Source that cannot answer, standing in for any reason a query fails.

    Lets the test choose the failure a task has to surface, instead of arranging the
    conditions that would provoke it.
    """

    failure: BaseException
    """
    What answering the query raises.
    """

    def look_for(self, *, query: PerceptionQuery) -> list[Detection]:
        raise self.failure


def test_perception_task_reports_a_failed_query_as_itself(
    pr2_apartment_context, whole_scene_region, rclpy_node
):
    """
    A detection that could not be made must reach the plan as the failure it was, not as
    a motion that merely did not finish, so failure handling can tell the reasons apart.

    The source raises on the tick, which is the same way a
    :class:`~cramph.node.CancelStatechart` aborts a chart.
    """
    world, view, extensions = pr2_apartment_context
    query = PerceptionQuery(
        semantic_annotation=Milk, region=whole_scene_region, robot=view, world=world
    )
    task = PerceptionTask(query=query, answered_by=PerceptionSource.WORLD_MODEL)
    build_perception_task(task, world, rclpy_node)
    task.perception_source = UnanswerablePerception(
        failure=PerceptionSourceUnavailable(action_name=ROBOKUDO_QUERY_ACTION_NAME)
    )

    with pytest.raises(PerceptionSourceUnavailable):
        run_perception_task(task)


def test_perception_task_answers_its_query_only_once(
    pr2_apartment_context, whole_scene_region, rclpy_node, robokudo_query_server
):
    """
    The query is expensive, so a task that is ticked again after it answered must report
    what it already found instead of asking the pipeline a second time.
    """
    world, view, extensions = pr2_apartment_context
    query = PerceptionQuery(
        semantic_annotation=Milk, region=whole_scene_region, robot=view, world=world
    )
    task = PerceptionTask(query=query, answered_by=PerceptionSource.ROBOKUDO)
    build_perception_task(task, world, rclpy_node)

    run_perception_task(task)
    assert task.on_tick() == ObservationStateValue.TRUE

    assert robokudo_query_server.received_types == ["milk"]


def receiving_world_kwargs(world: World) -> dict:
    """
    Build the deserialization keyword arguments a controller receiving a chart builds.

    :param world: The world the arriving chart is resolved against.
    :return: The tracker and world keyword arguments.
    """
    tracker = WorldEntityWithIDKwargsTracker.from_world(world=world)
    return {"world": world, **tracker.create_kwargs()}


def test_perception_task_survives_a_json_round_trip(
    pr2_apartment_context, whole_scene_region
):
    """
    On the real robot the chart is serialized to a controller holding its own copy of
    the world, so the query has to arrive pointing at that copy's entities rather than
    at the ones it was built from.

    Deserializing into a separate world is what makes this meaningful: resolving the robot
    and the region's frame by id can only be seen to work when the objects behind those
    ids are not the ones that were serialized.
    """
    world, view, extensions = pr2_apartment_context
    receiving_world = deepcopy(world)
    query = PerceptionQuery(
        semantic_annotation=Milk, region=whole_scene_region, robot=view, world=world
    )
    task = PerceptionTask(query=query, answered_by=PerceptionSource.ROBOKUDO)

    restored = from_json(to_json(task), **receiving_world_kwargs(receiving_world))

    assert restored.answered_by == PerceptionSource.ROBOKUDO
    assert restored.query.semantic_annotation is Milk
    assert restored.query.world is receiving_world
    assert restored.query.robot is receiving_world.get_world_entity_with_id_by_id(
        entity_id=view.id
    )
    assert restored.query.region.origin.reference_frame is receiving_world.root


def test_detect_action_reads_the_world_model_when_the_robot_is_simulated(
    pr2_apartment_context,
):
    """
    The action is written once and run in both worlds, so which source answers it is
    decided by the executor running the plan rather than by the plan itself.
    """
    world, view, extensions = pr2_apartment_context
    plan = DetectAction(technique=DetectionTechnique.TYPES, object_sem_annotation=Milk)

    tasks = [
        node
        for node in motion_nodes_of(plan, extensions)
        if isinstance(node, PerceptionTask)
    ]
    assert [type(task) for task in tasks] == [PerceptionTask]
    assert tasks[0].answered_by is PerceptionSource.WORLD_MODEL


def test_detect_action_reads_the_world_model_when_the_robot_is_physically_simulated(
    pr2_apartment_context,
):
    """
    A physically simulated world is still a simulated one: what is in it is known
    exactly, so there is no perception pipeline to ask.
    """
    world, view, extensions = pr2_apartment_context
    plan = DetectAction(technique=DetectionTechnique.TYPES, object_sem_annotation=Milk)

    [task] = [
        node
        for node in motion_nodes_in_physics_of(plan, extensions)
        if isinstance(node, PerceptionTask)
    ]
    assert task.answered_by is PerceptionSource.WORLD_MODEL


def test_detect_action_asks_robokudo_on_the_real_robot(pr2_apartment_context) -> None:
    """
    Only the real robot does not know what is in front of it, so only it asks its
    perception pipeline.
    """
    world, view, extensions = pr2_apartment_context
    plan = DetectAction(technique=DetectionTechnique.TYPES, object_sem_annotation=Milk)
    executor = robot_executor(extensions)

    executor.prepare(statechart=statechart_of(executor, plan))

    [task] = [node for node in plan.descendants if isinstance(node, PerceptionTask)]
    assert task.answered_by is PerceptionSource.ROBOKUDO


def test_perception_task_survives_a_chart_round_trip(
    pr2_apartment_context, whole_scene_region
):
    """
    What actually crosses to the controller is the whole motion state chart as JSON
    text, not the task on its own, so the trip is only proven by making it as the chart.

    Going through :func:`json.dumps` is part of the point: a value that survives
    ``to_json`` but is not JSON at all would pass a round trip that skipped the text.
    """
    world, view, extensions = pr2_apartment_context
    receiving_world = deepcopy(world)
    query = PerceptionQuery(
        semantic_annotation=Milk, region=whole_scene_region, robot=view, world=world
    )
    chart = Statechart(context=StatechartContext(world=world))
    chart.add_node(
        node=(
            task := PerceptionTask(query=query, answered_by=PerceptionSource.ROBOKUDO)
        )
    )
    chart.add_node(node=EndMotion.when_true(node=task))

    restored_chart = Statechart.from_json(
        data=json.loads(json.dumps(chart.to_json())),
        context=StatechartContext(world=receiving_world),
        **receiving_world_kwargs(receiving_world),
    )

    restored_tasks = [
        node for node in restored_chart.nodes if isinstance(node, PerceptionTask)
    ]
    assert len(restored_tasks) == 1
    assert restored_tasks[0].answered_by == PerceptionSource.ROBOKUDO
    assert restored_tasks[0].query.world is receiving_world
    assert restored_tasks[
        0
    ].query.robot is receiving_world.get_world_entity_with_id_by_id(entity_id=view.id)


def test_detection_in_a_chart_corrects_a_reach_planned_before_it(
    pr2_apartment_context, whole_scene_region, rclpy_node, robokudo_query_server
):
    """
    Why perception belongs in the chart at all: a reach compiled alongside the detection
    still binds its goal when it starts, so it follows the object to where the detection
    put it rather than to the pose the plan was expanded against.
    """
    world, view, extensions = pr2_apartment_context
    milk_body = world.get_body_by_name(name="milk.stl")
    query = PerceptionQuery(
        semantic_annotation=Milk, region=whole_scene_region, robot=view, world=world
    )
    detection = PerceptionTask(query=query, answered_by=PerceptionSource.ROBOKUDO)
    reach = CartesianPosition(
        kinematic_chain=KinematicChain(
            root=world.root, tip=view.right_arm.end_effector.tool_frame
        ),
        goal_point=Point3Dimensional(reference_frame=milk_body),
        name="MoveTCP",
    )
    statechart = build_perception_task(detection, world, rclpy_node)
    statechart.add_node(node=reach)
    reach.build()

    run_perception_task(detection)
    reach.on_start()

    np.testing.assert_allclose(
        reach.root_T_goal_reference_frame.position.evaluate().flatten()[:3],
        PERCEIVED_MILK_POSITION,
        atol=1e-9,
    )


# %% a failed detection inside a plan


def test_a_detection_that_sees_nothing_lets_the_next_alternative_run(
    pr2_apartment_context,
) -> None:
    """
    What a search is built on: a look that found nothing has to leave the plan able to
    run the next alternative, so the object is still found by the one that does see it.
    """
    world, view, extensions = pr2_apartment_context
    plan = TryInOrder(
        nodes=[
            not_seen := DetectAction(
                technique=DetectionTechnique.TYPES, object_sem_annotation=Bowl
            ),
            seen := DetectAction(
                technique=DetectionTechnique.TYPES, object_sem_annotation=Milk
            ),
        ]
    )

    run_plan(plan, extensions)

    assert not_seen.life_cycle_state == LifeCycleValue.FAILED
    assert seen.life_cycle_state == LifeCycleValue.SUCCEEDED


def test_a_detection_looks_only_inside_the_box_it_is_given(
    pr2_apartment_context, empty_region
) -> None:
    """
    A box handed to the detection replaces the robot's default view of the scene, so the
    milk the robot sees otherwise is not found outside it.
    """
    world, view, extensions = pr2_apartment_context
    detection = DetectAction(
        technique=DetectionTechnique.TYPES,
        object_sem_annotation=Milk,
        detection_box=empty_region,
    )

    with pytest.raises(MotionDidNotFinish):
        run_plan(detection, extensions)

    assert detection.life_cycle_state == LifeCycleValue.FAILED


def test_a_detection_without_a_box_looks_as_far_to_every_side_of_the_robot(
    pr2_apartment_context,
) -> None:
    """
    A camera may face any way from the base, so what it sees beside or behind the robot
    is not cut off by the box a detection looks in by default.
    """
    world, view, extensions = pr2_apartment_context
    [task] = [
        node
        for node in motion_nodes_of(
            DetectAction(
                technique=DetectionTechnique.TYPES, object_sem_annotation=Milk
            ),
            extensions,
        )
        if isinstance(node, PerceptionTask)
    ]
    distance = DetectAction.default_detection_distance / 2

    for x, y in [(distance, 0), (-distance, 0), (0, distance), (0, -distance)]:
        assert task.query.region.contains(
            point=Point3Dimensional(x, y, distance, reference_frame=view.root)
        )


def test_a_detection_needs_an_object_type_or_a_box(pr2_apartment_context) -> None:
    """
    Without either, nothing says what the detection is looking for.
    """
    world, view, extensions = pr2_apartment_context

    with pytest.raises(DetectionTargetMissing):
        motion_nodes_of(DetectAction(technique=DetectionTechnique.TYPES), extensions)
