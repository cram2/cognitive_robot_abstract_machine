"""Adapt the external Simox service to object-relative grasp candidates."""

from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import dataclass
from enum import StrEnum
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic
from xml.etree.ElementTree import Element, ElementTree, SubElement

import numpy as np
from typing_extensions import TYPE_CHECKING

from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Pose3Dimensional,
)
from coraplex.external_interfaces.exceptions import (
    InvalidSimoxResponse,
    NoSimoxCandidates,
    SimoxPlanningFailed,
)
from semantic_digital_twin.adapters.ros.ros2_to_semdt_converters import (
    PoseToSemDTConverter,
)
from semantic_digital_twin.adapters.ros.semdt_to_ros2_converters import (
    PoseToRos2Converter,
)
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate

if TYPE_CHECKING:
    from geometry_msgs.msg import Pose as RosPose
    from grasp_planner_msgs.srv import PlanGrasp
    from rclpy.client import Client
    from rclpy.node import Node
    from semantic_digital_twin.robots.robot_parts import Arm
    from semantic_digital_twin.semantic_annotations.mixins import IsGraspable
    from semantic_digital_twin.world_description.world_entity import Body

# %% service data


class SimoxInterface(StrEnum):
    """ROS interface identifiers for the external planner."""

    MODULE = "grasp_planner_msgs.srv"
    TOPIC = "/plan_grasp"


class SimoxEmptySearch(StrEnum):
    """Empty search outcomes from the existing ROS response contract."""

    EXHAUSTED = "No valid grasps found"
    BUDGET_EXHAUSTED = "No valid grasps found before the search budget expired"


class SimoxObjectFormat(StrEnum):
    """Object document names understood by the external mesh loader."""

    MESH = "object.stl"
    DOCUMENT = "object.xml"
    ROOT = "ManipulationObject"
    VISUALIZATION = "Visualization"
    COLLISION = "CollisionModel"
    FILE = "File"
    STL = "stl"


@dataclass(kw_only=True)
class SimoxConfiguration:
    """Select a Simox robot bundle, calibrate its tool and set the search budget."""

    robot_model_path: Path
    """Robot XML readable by the service process."""
    end_effector_name: str
    """End effector declared in the external robot XML."""
    simox_T_tool: HomogeneousTransformationMatrix3Dimensional
    """CoraPlex tool frame expressed in the external tool frame."""
    preshape_name: str = "open"
    """External model's open-hand configuration."""
    kinematic_chain_name: str = ""
    """Optional external IK chain; empty leaves reachability to CoraPlex."""
    num_grasps_to_plan: int = 15
    """Maximum number of candidate grasps requested."""
    quality_threshold: float = 0.001
    """Minimum quality requested from Simox."""
    timeout_ms: int = 30000
    """Whole ROS call budget in milliseconds, including discovery and conversion."""

    @classmethod
    def from_pr2_model(cls, *, robot_model_path: Path) -> SimoxConfiguration:
        """Calibrate the PR2 model whose tool is at 0.13 m with +90 degree pitch."""
        return cls(
            robot_model_path=robot_model_path,
            end_effector_name="r_gripper",
            simox_T_tool=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                z=0.05, pitch=-np.pi / 2
            ),
        )


@dataclass(kw_only=True)
class SimoxRequest:
    """One planning request in the external robot's base frame."""

    configuration: SimoxConfiguration
    """Robot and search parameters."""
    object_model_path: Path
    """Object XML readable by the service process."""
    object_pose: Pose3Dimensional
    """Object placement in the robot base frame, in metres."""


@dataclass(kw_only=True)
class SimoxResponse:
    """Parallel arrays returned by Simox, with poses already in metres."""

    grasp_poses: list[Pose3Dimensional]
    """External tool goals in the requested robot base frame."""
    qualities: list[float]
    """Planner quality for each pose."""
    are_force_closure: list[bool]
    """Measured force-closure result for each pose."""


@dataclass(kw_only=True)
class RankedGrasp:
    """A standard grasp candidate together with its external evaluation."""

    candidate: GraspCandidate
    """Grasp expressed relative to the grasped object's root."""
    quality: float
    """Simox quality of the original pose."""
    is_force_closure: bool
    """Whether Simox measured force closure for this pose."""


# %% transport


@dataclass(kw_only=True)
class SimoxService(ABC):
    """The external planner boundary, independent of ROS lifecycle ownership."""

    @abstractmethod
    def plan(self, *, request: SimoxRequest) -> SimoxResponse:
        """Return evaluated tool poses, or raise when the request cannot complete."""


@dataclass(kw_only=True)
class RosSimoxService(SimoxService):
    """Call Simox through a borrowed node with an executor already spinning."""

    node: Node
    """Node owned and spun by the caller."""
    service_name: str = SimoxInterface.TOPIC
    """Service address."""
    availability_timeout: float = 3.0
    """Seconds to wait for discovery."""
    response_grace_period: float = 5.0
    """Deprecated compatibility field. The configured deadline includes transport."""

    def plan(self, *, request: SimoxRequest) -> SimoxResponse:
        timeout_ms = request.configuration.timeout_ms
        if timeout_ms <= 0:
            raise SimoxPlanningFailed(
                reason="A positive service call budget is required"
            )
        deadline = monotonic() + timeout_ms / 1000
        service_type = import_module(SimoxInterface.MODULE).PlanGrasp
        with ExitStack() as cleanup:
            client = self.node.create_client(service_type, self.service_name)
            cleanup.callback(self.node.destroy_client, client)
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise SimoxPlanningFailed(reason="Service call timed out during setup")
            available = client.wait_for_service(
                timeout_sec=min(self.availability_timeout, remaining)
            )
            if monotonic() >= deadline:
                raise SimoxPlanningFailed(
                    reason="Service call timed out during discovery"
                )
            if not available:
                raise SimoxPlanningFailed(reason="Service is unavailable")
            response = self._request_grasps(
                client=client,
                message=service_type.Request(),
                request=request,
                deadline=deadline,
            )
        if monotonic() >= deadline:
            raise SimoxPlanningFailed(reason="Service response timed out")
        result = self._convert_response(response=response)
        if monotonic() >= deadline:
            raise SimoxPlanningFailed(
                reason="Service response timed out during conversion"
            )
        return result

    @staticmethod
    def _request_grasps(
        *,
        client: Client,
        message: PlanGrasp.Request,
        request: SimoxRequest,
        deadline: float,
    ) -> PlanGrasp.Response | None:
        """Wait for the external service within the remaining call budget."""
        configuration = request.configuration
        message.robot_model_path = str(configuration.robot_model_path)
        message.object_model_path = str(request.object_model_path)
        message.end_effector_name = configuration.end_effector_name
        message.kinematic_chain_name = configuration.kinematic_chain_name
        message.preshape_name = configuration.preshape_name
        message.num_grasps_to_plan = configuration.num_grasps_to_plan
        message.quality_threshold = configuration.quality_threshold
        message.object_pose = PoseToRos2Converter.convert(data=request.object_pose)
        remaining_ms = int((deadline - monotonic()) * 1000)
        if remaining_ms <= 0:
            raise SimoxPlanningFailed(reason="Service call timed out before dispatch")
        message.timeout_ms = min(configuration.timeout_ms, remaining_ms)
        completion = Event()
        future = client.call_async(message)
        future.add_done_callback(lambda completed: completion.set())
        if not completion.wait(max(0.0, deadline - monotonic())):
            future.cancel()
            raise SimoxPlanningFailed(reason="Service response timed out")
        return future.result()

    def _convert_response(
        self, *, response: PlanGrasp.Response | None
    ) -> SimoxResponse:
        """Decode the service reply and distinguish a valid empty search from errors."""
        if response is None:
            raise SimoxPlanningFailed(reason="No response")
        if response.success:
            return SimoxResponse(
                grasp_poses=[
                    self.pose_from_message(message=pose)
                    for pose in response.grasp_poses
                ],
                qualities=list(response.qualities),
                are_force_closure=list(response.are_force_closure),
            )
        if response.error_message not in SimoxEmptySearch:
            raise SimoxPlanningFailed(reason=response.error_message)
        if response.grasp_poses or response.qualities or response.are_force_closure:
            raise InvalidSimoxResponse(reason="Empty search included candidate data")
        raise NoSimoxCandidates(reason=response.error_message)

    @staticmethod
    def pose_from_message(*, message: RosPose) -> Pose3Dimensional:
        """Validate and normalize a metre-valued ROS pose without assigning a frame."""
        if not np.isfinite(
            [message.position.x, message.position.y, message.position.z]
        ).all():
            raise InvalidSimoxResponse(reason="Non-finite position")
        quaternion = np.array(
            [
                message.orientation.x,
                message.orientation.y,
                message.orientation.z,
                message.orientation.w,
            ]
        )
        quaternion_norm = np.linalg.norm(quaternion)
        if not np.isfinite(quaternion_norm) or quaternion_norm == 0:
            raise InvalidSimoxResponse(reason="Invalid quaternion")
        normalized_message = deepcopy(message)
        (
            normalized_message.orientation.x,
            normalized_message.orientation.y,
            normalized_message.orientation.z,
            normalized_message.orientation.w,
        ) = map(float, quaternion / quaternion_norm)
        return PoseToSemDTConverter.convert(data=normalized_message)


# %% object export and candidate conversion


@dataclass(kw_only=True)
class SimoxGraspPlanner:
    """Generate standard candidates while retaining Simox's ranking metadata."""

    configuration: SimoxConfiguration
    """Model, calibration and search parameters."""
    service: SimoxService
    """Transport used to request grasps."""

    def plan_grasps_for_body(
        self, *, graspable: IsGraspable, arm: Arm, robot_frame: Body
    ) -> list[RankedGrasp]:
        """Plan for an annotation using an explicit robot base and gripper.

        The service must share the client's filesystem. Geometry is exported in
        metres, in the annotation root's frame. Returned candidates follow that root
        even when the object moves after the request.
        """
        world = graspable.root.space
        if world is None:
            raise SimoxPlanningFailed(reason="Object is not in a world")
        base_T_object = world.compute_forward_kinematics(
            root=robot_frame, tip=graspable.root
        )
        response = self._request_grasps(
            graspable=graspable, object_pose=base_T_object.pose
        )
        self._validate_response(response=response)
        return self._rank_candidates(
            response=response,
            graspable=graspable,
            arm=arm,
            object_T_base=base_T_object.inverse(),
        )

    def _request_grasps(
        self, *, graspable: IsGraspable, object_pose: Pose3Dimensional
    ) -> SimoxResponse:
        """Keep the exported mesh and XML alive for the duration of the request."""
        with TemporaryDirectory(prefix="coraplex-simox-") as directory:
            object_path = self.export_object(
                graspable=graspable, directory=Path(directory)
            )
            return self.service.plan(
                request=SimoxRequest(
                    configuration=self.configuration,
                    object_model_path=object_path,
                    object_pose=object_pose,
                )
            )

    @staticmethod
    def _validate_response(*, response: SimoxResponse) -> None:
        """Check that each returned pose has usable ranking metadata."""
        count = len(response.grasp_poses)
        if len(response.qualities) != count or len(response.are_force_closure) != count:
            raise InvalidSimoxResponse(
                reason="Pose, quality and force-closure counts differ"
            )
        if count == 0:
            raise NoSimoxCandidates(reason="No grasp candidates returned")
        if not np.isfinite(response.qualities).all():
            raise InvalidSimoxResponse(reason="Non-finite quality")

    def _rank_candidates(
        self,
        *,
        response: SimoxResponse,
        graspable: IsGraspable,
        arm: Arm,
        object_T_base: HomogeneousTransformationMatrix3Dimensional,
    ) -> list[RankedGrasp]:
        """Convert tool poses into object-relative grasps and sort by quality."""
        results = []
        gripper = arm.end_effector
        for pose, quality, force_closure in zip(
            response.grasp_poses, response.qualities, response.are_force_closure
        ):
            if not np.isfinite(pose.to_np()).all():
                raise InvalidSimoxResponse(reason="Non-finite pose")
            object_T_tool = (
                object_T_base
                @ pose.to_coordinate_change()
                @ self.configuration.simox_T_tool
            )
            object_T_grasp = (
                HomogeneousTransformationMatrix3Dimensional.from_point_rotation_matrix(
                    point=object_T_tool @ gripper.tool_P_grasp_when_closed,
                    rotation_matrix=object_T_tool.rotation @ gripper.tool_R_grasp,
                    reference_frame=graspable.root,
                )
            )
            results.append(
                RankedGrasp(
                    candidate=GraspCandidate(
                        graspable=graspable, grasp_pose=object_T_grasp.pose
                    ),
                    quality=float(quality),
                    is_force_closure=bool(force_closure),
                )
            )
        return sorted(results, key=lambda result: result.quality, reverse=True)

    @staticmethod
    def export_object(*, graspable: IsGraspable, directory: Path) -> Path:
        """Export the annotation's placed geometry in metres for the Simox STL loader."""
        mesh_path = directory / SimoxObjectFormat.MESH
        graspable.grasp_surface().export(mesh_path)
        root = Element(SimoxObjectFormat.ROOT, name=str(graspable.root.name))
        for tag in (SimoxObjectFormat.VISUALIZATION, SimoxObjectFormat.COLLISION):
            SubElement(
                SubElement(root, tag),
                SimoxObjectFormat.FILE,
                type=SimoxObjectFormat.STL,
            ).text = mesh_path.name
        object_path = directory / SimoxObjectFormat.DOCUMENT
        ElementTree(root).write(object_path, encoding="utf-8", xml_declaration=True)
        return object_path
