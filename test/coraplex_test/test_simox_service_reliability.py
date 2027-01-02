"""
Exercise the Simox deadline and distinguish empty searches from failures.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from rclpy.task import Future

from coraplex.external_interfaces import simox_grasp_planner as adapter
from coraplex.external_interfaces import exceptions
from coraplex.external_interfaces.simox_grasp_planner import (
    RosSimoxService,
    SimoxConfiguration,
    SimoxRequest,
)
from krrood_spatial_math.spatial_types import Pose3Dimensional
from semantic_digital_twin.adapters.ros.semdt_to_ros2_converters import (
    PoseToRos2Converter,
)

# %% Transport fixtures


@dataclass(kw_only=True)
class ServiceClock:
    """
    Clock whose time advances at each observable service phase.
    """

    elapsed: float = 0.0
    """
    Seconds consumed by the simulated call.
    """

    def read(self) -> float:
        """
        Return the elapsed service time.
        """
        return self.elapsed

    def complete_discovery(self, *, timeout_sec: float) -> bool:
        """
        Use a quarter second to discover the server.
        """
        self.elapsed = 0.25
        return True


@pytest.fixture
def request_message() -> SimoxRequest:
    """
    Use one second for the complete service call.
    """
    configuration = SimoxConfiguration.from_pr2_model(robot_model_path=Path("pr2.xml"))
    configuration.timeout_ms = 1000
    return SimoxRequest(
        configuration=configuration,
        object_model_path=Path("object.xml"),
        object_pose=Pose3Dimensional(),
    )


def response_future(*, response: Mock) -> Future:
    """
    Provide an already completed response without ROS discovery.
    """
    future = Future()
    future.set_result(response)
    return future


# %% Whole-call deadline


def test_discovery_reduces_server_budget(request_message: SimoxRequest) -> None:
    """
    Pass only the time left after discovery to the service.
    """
    clock = ServiceClock()
    node = Mock()
    client = node.create_client.return_value
    client.wait_for_service.side_effect = clock.complete_discovery
    client.call_async.return_value = response_future(
        response=Mock(success=True, grasp_poses=[], qualities=[], are_force_closure=[])
    )
    with (
        patch.object(adapter, "monotonic", create=True, side_effect=clock.read),
        patch.object(adapter, "import_module"),
    ):
        RosSimoxService(node=node).plan(request=request_message)
    assert client.call_async.call_args.args[0].timeout_ms == 750


def test_expired_budget_prevents_dispatch(request_message: SimoxRequest) -> None:
    """
    Reject an expired request before handing it to ROS.
    """
    request_message.configuration.timeout_ms = 0
    node = Mock()
    with (
        patch.object(adapter, "import_module"),
        pytest.raises(exceptions.SimoxPlanningFailed),
    ):
        RosSimoxService(node=node).plan(request=request_message)
    node.create_client.return_value.call_async.assert_not_called()


def test_late_conversion_rejects_response(request_message: SimoxRequest) -> None:
    """
    Discard a response when pose conversion crosses the deadline.
    """
    clock = ServiceClock()
    pose = Pose3Dimensional()
    node = Mock()
    client = node.create_client.return_value
    client.call_async.return_value = response_future(
        response=Mock(
            success=True,
            grasp_poses=[PoseToRos2Converter.convert(data=pose)],
            qualities=[0.7],
            are_force_closure=[True],
        )
    )

    def convert_pose(*, message: object) -> Pose3Dimensional:
        """
        Spend the rest of the budget on conversion.
        """
        clock.elapsed = 1.01
        return pose

    with (
        patch.object(adapter, "monotonic", create=True, side_effect=clock.read),
        patch.object(adapter, "import_module"),
        patch.object(RosSimoxService, "pose_from_message", side_effect=convert_pose),
        pytest.raises(exceptions.SimoxPlanningFailed),
    ):
        RosSimoxService(node=node).plan(request=request_message)
    node.destroy_client.assert_called_once_with(client)


# %% Empty-search classification


@pytest.mark.parametrize(
    "reason",
    ["No valid grasps found", "No valid grasps found before the search budget expired"],
)
def test_only_known_empty_search_raises_dedicated_failure(
    request_message: SimoxRequest, reason: str
) -> None:
    """
    Expose the paired service's empty search to opt-in callers.
    """
    node = Mock()
    node.create_client.return_value.call_async.return_value = response_future(
        response=Mock(
            success=False,
            error_message=reason,
            grasp_poses=[],
            qualities=[],
            are_force_closure=[],
        )
    )
    with (
        patch.object(adapter, "import_module"),
        pytest.raises(exceptions.SimoxPlanningFailed) as failure,
    ):
        RosSimoxService(node=node).plan(request=request_message)
    assert type(failure.value).__name__ == "NoSimoxCandidates"


def test_empty_search_with_candidate_data_is_invalid(
    request_message: SimoxRequest,
) -> None:
    """
    Reject an empty outcome carrying nonempty candidate fields.
    """
    node = Mock()
    node.create_client.return_value.call_async.return_value = response_future(
        response=Mock(
            success=False,
            error_message="No valid grasps found",
            grasp_poses=[],
            qualities=[0.8],
            are_force_closure=[],
        )
    )
    with (
        patch.object(adapter, "import_module"),
        pytest.raises(exceptions.InvalidSimoxResponse),
    ):
        RosSimoxService(node=node).plan(request=request_message)


def test_model_error_remains_a_service_failure(request_message: SimoxRequest) -> None:
    """
    Keep a model error distinct from a successful empty search.
    """
    node = Mock()
    node.create_client.return_value.call_async.return_value = response_future(
        response=Mock(success=False, error_message="Failed to load robot model")
    )
    with (
        patch.object(adapter, "import_module"),
        pytest.raises(exceptions.SimoxPlanningFailed) as failure,
    ):
        RosSimoxService(node=node).plan(request=request_message)
    assert type(failure.value) is exceptions.SimoxPlanningFailed
