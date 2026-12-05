"""
Worlds, visualizations and processes shared by the coraplex tests and demos.
"""

from __future__ import annotations

import logging
import os
import signal
import subprocess
import sys
import time
import unittest
from dataclasses import dataclass, field
from pathlib import Path
from typing_extensions import Callable

import numpy as np
import pytest

from semantic_digital_twin.adapters.mesh import STLParser
from semantic_digital_twin.adapters.urdf import URDFParser
from semantic_digital_twin.robots.robot_parts import Arm
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Milk,
)
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Pose3Dimensional,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import (
    FixedConnection,
    OmniDrive,
)
from semantic_digital_twin.world_description.world_entity import Body

from cramph.visualization import RvizVisualization
from cramph.executor import ExecutorExtension
from typing_extensions import TYPE_CHECKING

if TYPE_CHECKING:
    from rclpy.node import Node

logger = logging.getLogger(__name__)

try:
    import rclpy
    from semantic_digital_twin.adapters.ros.visualization.viz_marker import (
        VizMarkerPublisher,
    )
except ImportError:
    rclpy = None
    VizMarkerPublisher = None
    logger.info(
        "Could not import VizMarkerPublisher. This is probably because you are not running ROS."
    )


def selected_visualizations(ros_node: Node | None) -> list[ExecutorExtension]:
    """
    :param ros_node: The ROS node RViz publishes through.
    :return: An RViz visualization when ROS is available and `ros_node` is given, as
        executor extensions; empty when headless.

    .. note::
        Add the same visualizations to every executor of one demo. Each call returns a
        new one.
    """
    if VizMarkerPublisher is None or ros_node is None:
        return []
    return [RvizVisualization(ros_node=ros_node)]


def attach_tool(world: World, arm: Arm, tool_world: World, mount: dict) -> Body:
    """
    Rigidly attach a tool mesh to the arm's tool frame.

    :param world: The world the robot lives in.
    :param arm: The arm the tool is mounted on.
    :param tool_world: The world containing the parsed tool mesh.
    :param mount: Keyword arguments describing the mount transform.
    :return: The tool's root body inside ``world``.
    """
    tool_frame = arm.end_effector.tool_frame
    connection = FixedConnection(
        parent=tool_frame,
        child=tool_world.root,
        parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            reference_frame=tool_frame, **mount
        ),
    )
    with world.modify_world():
        world.merge_world(other=tool_world, root_connection=connection)
    return connection.child


def setup_world() -> World:
    """
    The apartment with a PR2 on an omnidirectional drive and a milk carton and a cereal
    box on a counter.
    """
    logger.setLevel(logging.DEBUG)

    pr2_sem_world = URDFParser.from_file(
        file_path="package://iai_pr2_description/robots/pr2_with_ft2_cableguide.xacro"
    ).create_world()
    apartment_world = URDFParser.from_file(
        file_path="package://iai_apartment/urdf/apartment.urdf"
    ).create_world()
    milk_world = STLParser(
        file_path="package://iai_objects/objects/milk.stl"
    ).create_world()
    cereal_world = STLParser(
        file_path="package://iai_objects/objects/breakfast_cereal.stl"
    ).create_world()
    # apartment_world.merge_world(pr2_sem_world)
    apartment_world.merge_world(other=milk_world)
    apartment_world.merge_world(other=cereal_world)

    with apartment_world.modify_world():
        pr2_root = pr2_sem_world.get_body_by_name(name="base_footprint")
        apartment_root = apartment_world.root
        c_root_bf = OmniDrive.create_with_dofs(
            parent=apartment_root, child=pr2_root, world=apartment_world
        )
        apartment_world.merge_world(other=pr2_sem_world, root_connection=c_root_bf)
        c_root_bf.origin = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=1.5, y=2.5, z=0, reference_frame=apartment_root
        )

    apartment_world.get_body_by_name(
        name="milk.stl"
    ).parent_connection.origin = (
        HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=2.37, y=2, z=1.0345, reference_frame=apartment_world.root
        )
    )
    apartment_world.get_body_by_name(
        name="breakfast_cereal.stl"
    ).parent_connection.origin = (
        HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=2.37, y=1.8, z=1.0487, reference_frame=apartment_world.root
        )
    )
    milk_view = Milk(root=apartment_world.get_body_by_name(name="milk.stl"))
    with apartment_world.modify_world():
        apartment_world.add_semantic_annotation(semantic_annotation=milk_view)

    return apartment_world


def _make_sine_scan_poses(
    anchor: Pose3Dimensional,
    lanes: int = 6,
    lane_spacing: float = 0.03,
    y_span: float = 0.18,
    amplitude: float = 0.005,
    wiggles: float = 1.0,
    points_per_lane: int = 16,
    lane_axis: str = "z",
) -> list[Pose3Dimensional]:
    """
    Generates a set of 3D poses following a sine wave pattern for scanning purposes.

    This function creates a series of 3D positions and orientations based on a
    sine wave pattern. The generated poses are arranged into multiple parallel
    lanes, with configurable parameters such as lane spacing, sine wave amplitude,
    number of waves (wiggles), and number of points per lane. The lanes can be
    aligned along either the x-axis or z-axis, and the scanning pattern is centered
    around the anchor pose provided.

    :param anchor:
        The starting pose that defines the reference frame, initial position,
        and orientation for the generated poses.

    :param lanes:
        The number of parallel lanes to generate in the scanning pattern. Default
        is 6.

    :param lane_spacing:
        The spacing between adjacent lanes. Default is 0.03.

    :param y_span:
        The range of y-coordinates over which the sine wave pattern is distributed
        in each lane. Default is 0.18.

    :param amplitude:
        The amplitude of the sine wave defining the deviation from the lane center.
        Default is 0.005.

    :param wiggles:
        The number of complete sine wave oscillations in each lane. Default is 1.0.

    :param points_per_lane:
        The number of discrete poses generated per lane. Default is 16.

    :param lane_axis:
        The axis along which the lanes are arranged. Accepted values are "x"
        or "z". Default is "z".

    :return:
        A list of PoseStamped objects, where each object defines a 3D pose in the
        generated scanning pattern.
    """
    x0 = anchor.x
    y0 = anchor.y
    z0 = anchor.z
    q = anchor.quaternion

    y_min = y0 - 0.5 * y_span
    y_max = y0 + 0.5 * y_span
    poses: list[Pose3Dimensional] = []

    if lane_axis not in ("x", "z"):
        raise ValueError(f"lane_axis must be 'x' or 'z', got: {lane_axis}")

    for i in range(lanes):
        yc = np.linspace(y_min, y_max, points_per_lane).flatten()
        if i % 2 == 1:
            yc = yc[::-1]

        phase = 2.0 * np.pi * wiggles * (yc - y_min) / max(y_span, 1e-9)
        wiggle = amplitude * np.sin(phase)
        if lane_axis == "x":
            lane_center = x0 + i * lane_spacing
            xc = lane_center + wiggle
            zc = np.full_like(yc, z0, dtype=float)
        else:
            lane_center = z0 + i * lane_spacing
            zc = lane_center + wiggle
            xc = np.full_like(yc, x0, dtype=float)

        for x, y, z in zip(xc, yc, zc):
            poses.append(
                Pose3Dimensional.from_xyz_quaternion(
                    pos_x=float(x),
                    pos_y=float(y),
                    pos_z=float(z),
                    quat_x=q.x,
                    quat_y=q.y,
                    quat_z=q.z,
                    quat_w=q.w,
                    reference_frame=anchor.reference_frame,
                )
            )
    return poses


READY_TIMEOUT = 180.0
SHUTDOWN_TIMEOUT = 60.0


@dataclass(kw_only=True)
class StandaloneProcess:
    """
    A component launched as its own process and stopped again when the test is done.
    """

    launcher_path: Path
    """
    Script to run.
    """

    is_ready: Callable[[], bool]
    """
    Whether the launched component is up yet.

    Supplied by the caller because only it knows what the component announces and which
    node to look from.
    """

    arguments: list[str] = field(default_factory=list)
    """
    Command-line arguments passed to the script.
    """

    ready_timeout: float = READY_TIMEOUT
    """
    How long to wait for :attr:`is_ready` to hold.
    """

    shutdown_timeout: float = SHUTDOWN_TIMEOUT
    """
    How long to let the process shut down after SIGINT before killing it.
    """

    process: subprocess.Popen | None = field(init=False, default=None)
    """
    The launched process, once started.
    """

    def start(self) -> None:
        """
        Launch the process and block until it is ready.
        """
        # Output is discarded rather than piped: an undrained pipe blocks the child once
        # it fills. start_new_session gives the process its own group, so it can be
        # signalled without hitting the test runner.
        self.process = subprocess.Popen(
            [sys.executable, str(self.launcher_path), *self.arguments],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
            env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
        )
        self.wait_until_ready()

    def wait_until_ready(self) -> None:
        """
        Block until the launched component announces itself.

        :raises TimeoutError: If it does not within :attr:`ready_timeout`.
        """
        deadline = time.monotonic() + self.ready_timeout
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                pytest.fail(
                    f"{self.launcher_path.name} died during start-up, "
                    f"rc={self.process.returncode}"
                )
            if self.is_ready():
                return
            time.sleep(0.5)
        raise TimeoutError(f"{self.launcher_path.name} never became ready")

    def stop(self) -> None:
        """
        Interrupt the process, killing it if it outstays its shutdown budget.
        """
        if self.process.poll() is not None:
            return
        os.killpg(os.getpgid(self.process.pid), signal.SIGINT)
        try:
            self.process.wait(timeout=self.shutdown_timeout)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()

    def __enter__(self) -> StandaloneProcess:
        self.start()
        return self

    def __exit__(self, exception_type, exception, traceback) -> None:
        self.stop()
