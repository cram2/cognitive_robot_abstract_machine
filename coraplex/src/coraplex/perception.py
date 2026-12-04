"""
Perception for robot plans: the queries a plan asks, the detections answering them, and
the interfaces and statechart task that perceive through the world or RoboKudo.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import timedelta

import numpy as np

from krrood.patterns.classproperty import classproperty
from coraplex.ticked_node import CoraplexTickedNode
from cramph.node import EndedByOwner, FailsOnObservingFalse
from cramph.context import ContextExtension
from cramph.data_types import ObservationStateValue
from giskardpy.motion_statechart.ros_context import RosContextExtension
from krrood.adapters.json_serializer import SubclassJSONSerializer, from_json, to_json
from rclpy.action import ActionClient
from rclpy.node import Node
from semantic_digital_twin.adapters.world_entity_kwargs_tracker import (
    WorldEntityWithIDKwargsTracker,
)
from semantic_digital_twin.reasoning.robot_predicates import VisibleTo
from semantic_digital_twin.robots.robot_parts import AbstractRobot
from semantic_digital_twin.semantic_annotations.mixins import IsPerceivable
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    RotationMatrix,
)
from krrood_spatial_math.spatial_types import (
    Pose3Dimensional,
    Point3Dimensional,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.geometry import VolumetricBoundingBox
from semantic_digital_twin.world_description.world_entity import (
    SemanticAnnotation,
    Body,
)
from typing_extensions import Any, Self, TYPE_CHECKING

from coraplex.datastructures.enums import PerceptionSource
from coraplex.exceptions import (
    AmbiguousDetection,
    PerceivedObjectNotInWorld,
    PerceptionSourceUnavailable,
    UnidentifiedDetections,
)

if TYPE_CHECKING:
    from robokudo_msgs.msg import ObjectDesignator

ROBOKUDO_QUERY_ACTION_NAME = "robokudo/query"
"""
Name of the action RoboKudo answers perception queries on.
"""

# %% queries


@dataclass(kw_only=True)
class PerceptionQuery(SubclassJSONSerializer):
    """
    What to look for and where.

    Travels to whichever process answers it, so the world and the robot are carried by
    reference and resolved against the world on the receiving side.
    """

    semantic_annotation: type[SemanticAnnotation]
    """
    The semantic annotation for which to perceive.
    """

    region: VolumetricBoundingBox
    """
    The region in which the object should be detected.
    """

    robot: AbstractRobot
    """
    ' Robot annotation of the robot that should perceive the object.
    """

    world: World
    """
    The world in which the object should be detected.
    """

    trust_detected_orientation: bool = True
    """
    Whether to also apply the perception source's detected orientation.

    When False, only the detected position is applied to the world; the object's
    existing orientation is kept. See :meth:`Detection.apply_to`.
    """

    def from_world(self) -> list[Body]:
        """
        Answer this query from the world model alone.

        :return: The bodies of the queried annotation that lie inside the region and are
            visible to the robot's camera. A body several matching annotations describe
            is one object, so it is reported once.
        """
        bodies = dict.fromkeys(
            body
            for semantic_annotation in self.world.get_semantic_annotations_by_type(
                semantic_annotation_type=self.semantic_annotation
            )
            for body in semantic_annotation.bodies
        )
        region_bodies = [
            body
            for body in bodies
            if self.region.contains(point=body.global_transform.position)
        ]

        robot_camera = self.robot.get_default_camera()
        return [
            body
            for body in region_bodies
            if VisibleTo(entity=body, camera=robot_camera)()
        ]

    def to_json(self, **kwargs) -> dict[str, Any]:
        result = super().to_json(**kwargs)
        result["semantic_annotation"] = to_json(self.semantic_annotation, **kwargs)
        result["region"] = to_json(self.region, **kwargs)
        result["robot_id"] = to_json(self.robot.id, **kwargs)
        result["trust_detected_orientation"] = self.trust_detected_orientation
        return result

    @classmethod
    def _from_json(cls, *, data: dict[str, Any], **kwargs) -> Self:
        tracker = WorldEntityWithIDKwargsTracker.from_kwargs(from_json_kwargs=kwargs)
        return cls(
            semantic_annotation=from_json(data["semantic_annotation"], **kwargs),
            region=from_json(data["region"], **kwargs),
            robot=tracker.get(key=from_json(data["robot_id"])),
            world=kwargs["world"],
            trust_detected_orientation=data.get("trust_detected_orientation", True),
        )


# %% detections


@dataclass(kw_only=True)
class Detection:
    """
    One object reported by a perception source.
    """

    semantic_annotation: type[SemanticAnnotation]
    """
    The annotation the perception source identified the object as.
    """

    pose: Pose3Dimensional
    """
    Where the perception source saw the object.
    """

    def apply_to(
        self, *, world: World, trust_orientation: bool = True
    ) -> list[IsPerceivable]:
        """
        Write this detection into ``world``, moving the perceived body to where it was
        seen.

        :param world: The world holding the annotations this detection refers to.
        :param trust_orientation: Whether to also apply the detected orientation. When
            False, only the detected position is applied and the body keeps its existing
            orientation; useful while a perception source's orientation estimate is not
            yet reliable enough for grasp planning.
        :return: The annotations that were updated.
        :raises PerceivedObjectNotInWorld: If the world holds no such annotation.
        :raises AmbiguousDetection: If the annotation describes more than one body.
        """
        matching_annotations = self.resolve_annotations(world=world)
        matching_annotation = matching_annotations[0]
        body = matching_annotation.root
        robot = world.get_semantic_annotations_by_type(
            semantic_annotation_type=AbstractRobot
        )[0]

        # Foundation Pose may return a upside down pose. this detects and fixes it by rotation around x by 180 degree
        detected_global_pose = world.transform(
            spatial_object=self.pose, target_frame=world.root
        ).to_coordinate_change()
        detected_global_pose = self._frame_with_z_up_and_x_towards(
            root_T_frame=detected_global_pose,
            root_P_target=robot.root.global_transform.position,
        )

        if trust_orientation:
            body.parent_connection.origin = detected_global_pose
        else:
            parent_T_object = world.transform(
                spatial_object=detected_global_pose,
                target_frame=body.parent_connection.parent,
            )
            parent_origin = body.parent_connection.origin
            body.parent_connection.origin = (
                HomogeneousTransformationMatrix3Dimensional.from_point_rotation_matrix(
                    point=parent_T_object.position,
                    rotation_matrix=parent_origin.rotation_matrix,
                    reference_frame=body.parent_connection.parent,
                )
            )
        return matching_annotations

    @staticmethod
    def _frame_with_z_up_and_x_towards(
        *,
        root_T_frame: HomogeneousTransformationMatrix3Dimensional,
        root_P_target: Point3Dimensional,
    ) -> HomogeneousTransformationMatrix3Dimensional:
        """
        Return ``root_T_frame`` rotated by 180° around its own axes so that its z axis
        points along the world z axis and its x axis points towards ``root_P_target`` as
        closely as those rotations allow.

        The position is left untouched, and every axis stays on the axis it started on.
        :param root_T_frame:``HomogeneousTransformationMatrix3Dimensional`` which will be rotated
        :param root_P_target:``Point3Dimensional`` towards which root_T_frame x axis will
            point
        :return: rotated transformation matrix
        """
        root_V_target = root_P_target - root_T_frame.position

        flip_z = root_T_frame[2, 2] < 0
        flip_x = root_T_frame.rotation_matrix.x_vector().dot(other=root_V_target) > 0

        return root_T_frame @ HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            roll=np.pi if flip_z and not flip_x else 0,
            pitch=np.pi if flip_z and flip_x else 0,
            yaw=np.pi if flip_x and not flip_z else 0,
        )

    def resolve_annotations(self, *, world: World) -> list[IsPerceivable]:
        """
        Find the annotations in ``world`` that this detection identified.

        Several annotations may describe the same body, which is not ambiguous; only an
        annotation describing more than one body is.

        :param world: The world to search.
        :return: The matching annotations, all sharing one root body.
        :raises PerceivedObjectNotInWorld: If the world holds no instance of the
            annotation.
        :raises AmbiguousDetection: If the matching annotations sit on different bodies.
        """
        candidates = world.get_semantic_annotations_by_type(
            semantic_annotation_type=self.semantic_annotation
        )
        if not candidates:
            raise PerceivedObjectNotInWorld(
                semantic_annotation=self.semantic_annotation
            )
        bodies = {annotation.root for annotation in candidates}
        if len(bodies) > 1:
            raise AmbiguousDetection(
                semantic_annotation=self.semantic_annotation, body_count=len(bodies)
            )
        return candidates


# %% perception sources


class PerceptionInterface(ABC):
    """
    A source of detections.
    """

    @abstractmethod
    def look_for(self, *, query: PerceptionQuery) -> list[Detection]:
        """
        Report every object this source sees for a perception query.

        :param query: What to look for and where.
        :return: One detection per object seen, empty when the source saw nothing.
        """

    def detect(
        self, *, query: PerceptionQuery, accept_first_if_multiple: bool = False
    ) -> Detection | None:
        """
        Answer a perception query with the one object it asked about.

        :param query: What to look for and where.
        :param accept_first_if_multiple: Whether several candidates may be resolved by
            taking the first one. When False, several candidates raise
            :class:`~coraplex.exceptions.UnidentifiedDetections` instead of being chosen
            between.
        :return: The object this source saw, None when it saw nothing.
        :raises UnidentifiedDetections: If several candidates were seen and none of them
            may be picked.
        """
        detections = self.look_for(query=query)
        if not detections:
            return None
        if len(detections) > 1 and not accept_first_if_multiple:
            raise UnidentifiedDetections(
                semantic_annotation=query.semantic_annotation,
                candidate_count=len(detections),
            )
        return detections[0]

    @staticmethod
    def from_source(
        *, source: PerceptionSource, ros_node: Node | None = None
    ) -> PerceptionInterface:
        """
        :param source: The kind of source that answers the queries.
        :param ros_node: Node a RoboKudo pipeline is reached through.
        :return: The source to answer queries with.
        """
        match source:
            case PerceptionSource.WORLD_MODEL:
                return WorldPerception()
            case PerceptionSource.ROBOKUDO:
                return RoboKudoPerception(ros_node=ros_node)


@dataclass(kw_only=True)
class WorldPerception(PerceptionInterface):
    """
    Source that reads the objects straight out of the world model.

    Reports what a perfect sensor would see: every body of the queried annotation that
    lies inside the region and is visible to the robot's camera, at the pose the world
    already holds.
    """

    def look_for(self, *, query: PerceptionQuery) -> list[Detection]:
        annotation_by_body = {}
        for annotation in query.world.get_semantic_annotations_by_type(
            semantic_annotation_type=query.semantic_annotation
        ):
            annotation_by_body.setdefault(annotation.root, type(annotation))

        return [
            Detection(
                semantic_annotation=annotation_by_body[body], pose=body.global_pose
            )
            for body in query.from_world()
            if body in annotation_by_body
        ]


@dataclass(kw_only=True)
class RoboKudoPerception(PerceptionInterface):
    """
    Source that asks a running RoboKudo pipeline over its query action.
    """

    ros_node: Node
    """
    Node the action client is created on.
    """

    action_name: str = ROBOKUDO_QUERY_ACTION_NAME
    """
    Action RoboKudo answers queries on.
    """

    server_timeout: timedelta = field(default=timedelta(seconds=10))
    """
    How long to wait for the action server before giving up.
    """

    def look_for(self, *, query: PerceptionQuery) -> list[Detection]:
        # RoboKudo's messages only exist where its pipeline is installed, so they are
        # imported here rather than at module level: reading the world in simulation must
        # not depend on them.
        from robokudo_msgs.action import Query
        from robokudo_msgs.msg import ObjectDesignator

        client = ActionClient(self.ros_node, Query, self.action_name)
        if not client.wait_for_server(timeout_sec=self.server_timeout.total_seconds()):
            raise PerceptionSourceUnavailable(action_name=self.action_name)

        goal = Query.Goal(
            obj=ObjectDesignator(type=query.semantic_annotation.__name__.lower())
        )
        result = client.send_goal(goal).result
        return [
            self._to_detection(designator=designator, query=query)
            for designator in result.res
            if designator.pose
            and self._can_be_requested_object(designator=designator, query=query)
        ]

    @staticmethod
    def _can_be_requested_object(
        *, designator: ObjectDesignator, query: PerceptionQuery
    ) -> bool:
        """
        Whether a reported designator could be the object the query asked for.

        A pipeline that only localizes reports no class label, and every object it found
        is then a candidate. One that classifies lets the objects that were not asked
        for be discarded here.

        :param designator: The designator the pipeline reported.
        :param query: The query it was answering.
        :return: True if the designator is a candidate for the requested object.
        """
        if not designator.type:
            return True
        return (
            designator.type.strip().lower()
            == query.semantic_annotation.__name__.lower()
        )

    def _to_detection(
        self, *, designator: ObjectDesignator, query: PerceptionQuery
    ) -> Detection:
        """
        Convert one RoboKudo object designator into a detection.

        The detection is identified as the queried annotation: a pipeline that classifies
        has already been narrowed to it by :meth:`_can_be_requested_object`, and one that
        only localizes answered where the queried object is.

        :param designator: The designator RoboKudo reported.
        :param query: The query it was answering, supplying the annotation and the frame.
        :return: The detection carrying the queried annotation and the reported pose.
        """
        world = query.world
        pose_stamped = designator.pose[0]
        return Detection(
            semantic_annotation=query.semantic_annotation,
            pose=Pose3Dimensional.from_xyz_quaternion(
                pos_x=pose_stamped.pose.position.x,
                pos_y=pose_stamped.pose.position.y,
                pos_z=pose_stamped.pose.position.z,
                quat_x=pose_stamped.pose.orientation.x,
                quat_y=pose_stamped.pose.orientation.y,
                quat_z=pose_stamped.pose.orientation.z,
                quat_w=pose_stamped.pose.orientation.w,
                reference_frame=world.get_kinematic_structure_entity_by_name(
                    name=pose_stamped.header.frame_id
                ),
            ),
        )


# %% perceiving inside the motion chart


@dataclass(eq=False, repr=False, kw_only=True)
class PerceptionTask(CoraplexTickedNode, EndedByOwner, FailsOnObservingFalse):
    """
    Statechart node that answers a perception query and writes what it saw into the
    world.

    The node moves nothing, so it adds no motion constraints and its owner decides when
    it succeeded, like a task of a motion. The query is answered on the node's first tick,
    so the whole detection takes one tick however long the source needs to reply, and the
    node then observes ``TRUE`` so the surrounding sequence continues. A source that saw
    nothing makes it observe ``FALSE``, which fails it, so a surrounding
    :class:`~cramph.composites.TryInOrder` can go and look somewhere else.

    .. warning:: That tick blocks until the source replies, which on the real robot holds
        up the control loop for as long as the pipeline takes to answer.
    """

    query: PerceptionQuery
    """
    What to look for and where.
    """

    answered_by: PerceptionSource
    """
    Which kind of source answers the query.

    Carried by the node rather than read from the context, because on the real robot the
    chart is answered in the controller's process, whose context does not say how the
    plan is executed.
    """

    perception_source: PerceptionInterface | None = field(init=False, default=None)
    """
    The source answering the query, resolved during :meth:`set_up`.
    """

    _observation: ObservationStateValue | None = field(
        init=False, default=None, repr=False
    )
    """
    The observation this node keeps once the query has been answered, None before that.
    """

    accept_first_if_multiple: bool = False
    """
    Whether several candidates may be resolved by taking the first one.

    When False, several candidates raise
    :class:`~coraplex.exceptions.UnidentifiedDetections` instead of being chosen between.
    """

    @classproperty
    def required_context_extensions(cls) -> tuple[type[ContextExtension], ...]:
        return super().required_context_extensions + (RosContextExtension,)

    def set_up(self) -> None:
        """
        Extends :meth:`~cramph.node.StatechartNode.set_up` by choosing the
        :attr:`perception_source` that answers for :attr:`answered_by`.
        """
        super().set_up()
        self.perception_source = PerceptionInterface.from_source(
            source=self.answered_by,
            ros_node=self.context.require_extension(
                extension_type=RosContextExtension
            ).ros_node,
        )

    def on_start(self) -> None:
        self._observation = None

    def on_tick(self) -> ObservationStateValue | None:
        if self._observation is None:
            self._observation = self._answer_query()
        return self._observation

    def _answer_query(self) -> ObservationStateValue:
        """
        Answer the query and write what was seen into the world.

        :return: True once the object was seen, False when the source saw nothing.
        """
        detection = self.perception_source.detect(
            query=self.query, accept_first_if_multiple=self.accept_first_if_multiple
        )
        if detection is None:
            return ObservationStateValue.FALSE
        detection.apply_to(
            world=self.query.world,
            trust_orientation=self.query.trust_detected_orientation,
        )
        return ObservationStateValue.TRUE
