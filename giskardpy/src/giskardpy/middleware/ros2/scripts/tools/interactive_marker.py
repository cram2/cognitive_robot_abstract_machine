"""
A ROS 2 tool that lets a user drag markers in RViz to move the tips of kinematic chains
to Cartesian poses.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from threading import Thread

import rclpy
from interactive_markers.interactive_marker_server import InteractiveMarkerServer
from rclpy import Parameter
from visualization_msgs.msg import InteractiveMarker, InteractiveMarkerControl, Marker
from visualization_msgs.msg import InteractiveMarkerFeedback

from cramph.exceptions import StatechartRunCancelledError
from cramph.monitors import CountSeconds
from cramph.statechart import Statechart
from giskardpy.exceptions import UnpairedKinematicChainParametersError
from giskardpy.middleware.ros2.giskard_peer_executor import GiskardPeerExecutor
from giskardpy.motion_statechart.graph_node import EndMotion
from giskardpy.motion_statechart.tasks.cartesian_tasks import CartesianPose
from krrood.patterns.called_positionally import called_positionally
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from semantic_digital_twin.adapters.ros import background_node
from semantic_digital_twin.world_description.kinematic_chain import KinematicChain
from semantic_digital_twin.world_description.world_entity import (
    KinematicStructureEntity,
)

# %% kinematic chain endpoints


@dataclass(kw_only=True, frozen=True)
class RootTipPair:
    """
    The two links that delimit a kinematic chain a marker controls.
    """

    root_link: str
    """
    Name of the link the chain starts at.
    """

    tip_link: str
    """
    Name of the link the chain ends at.
    """

    @classmethod
    def pair_up(
        cls, *, root_links: list[str], tip_links: list[str]
    ) -> list[RootTipPair]:
        """
        Pair each root link with the tip link at the same index.

        :param root_links: Names of the links the chains start at.
        :param tip_links: Names of the links the chains end at.
        :raises UnpairedChainEndpointParametersError: If the two lists differ in length.
        :return: The endpoints of every chain.
        """
        if len(root_links) != len(tip_links):
            raise UnpairedKinematicChainParametersError(
                root_links=root_links, tip_links=tip_links
            )
        return [
            cls(root_link=root_link, tip_link=tip_link)
            for root_link, tip_link in zip(root_links, tip_links)
        ]


# %% the marker node


@dataclass(kw_only=True)
class InteractiveMarkerNode:
    """
    ROS 2 node that manages interactive markers for Cartesian pose control.

    This node creates interactive markers for specified kinematic chains and allows
    users to manipulate them via RViz. When a marker is moved, it runs a motion towards
    it with Giskard, cancelling the motion that still runs.

    The chains to control may be supplied directly as a constructor argument. When
    omitted, they are read from the ``root_links`` and ``tip_links`` ROS 2 node
    parameters, which allows configuration via a launch file.

    Example Node for .launch.py:

    .. code-block:: python

        Node(
            package="giskardpy_ros",
            executable="interactive_marker",
            name="giskard_interactive_marker",
            parameters=[
                {
                    "root_links": ["map", "map", "map"],
                    "tip_links": [
                        "r_gripper_tool_frame",
                        "l_gripper_tool_frame",
                        "base_footprint",
                    ],
                }
            ],
            output="screen",
        ),
    """

    motion_timeout_seconds: float = 20
    """
    Timeout in seconds for motion execution.
    """

    chains: list[RootTipPair] | None = None
    """
    The kinematic chains to create a marker for.

    When ``None``, read from the ``root_links`` and ``tip_links`` ROS 2 parameters.
    """

    giskard: GiskardPeerExecutor = field(init=False)
    """
    Runs the motions with Giskard.
    """

    motion_runner: ThreadPoolExecutor = field(init=False)
    """
    Runs one motion at a time, so that the marker server stays responsive meanwhile.
    """

    running_motion: Future | None = field(init=False, default=None)
    """
    The motion run last, ``None`` before the first one.
    """

    markers: dict[str, KinematicChainMarker] = field(init=False)
    """
    Dictionary mapping marker names to KinematicChainMarker instances.
    """

    server: InteractiveMarkerServer | None = field(init=False)
    """
    Interactive marker server for RViz.
    """

    def __post_init__(self) -> None:
        """
        Sets up the Giskard client, resolves the chains to control, creates markers, and
        initializes the interactive marker server.

        When no chains were passed to the constructor, they are paired up from the
        ``root_links`` and ``tip_links`` ROS 2 node parameters.

        :raises UnpairedChainEndpointParametersError: If the two node parameters differ
            in length.
        :raises WorldEntityNotFoundError: If kinematic structure entities cannot be
            found.
        """
        self.giskard = GiskardPeerExecutor.from_node(node=background_node.get_node())
        self.motion_runner = ThreadPoolExecutor(max_workers=1)
        self.markers = {}
        self.server = None

        if self.chains is None:
            self.chains = self._read_chains_from_parameters()

        self._initialize_markers()
        self._setup_marker_server()

    def _read_chains_from_parameters(self) -> list[RootTipPair]:
        """
        Pair up the chains declared by the ``root_links`` and ``tip_links`` node
        parameters.

        :raises UnpairedChainEndpointParametersError: If the two parameters differ in
            length.
        :return: The endpoints of every declared chain.
        """
        background_node.get_node().declare_parameters(
            namespace="",
            parameters=[
                ("root_links", Parameter.Type.STRING_ARRAY),
                ("tip_links", Parameter.Type.STRING_ARRAY),
            ],
        )
        return RootTipPair.pair_up(
            root_links=background_node.get_node().get_parameter("root_links").value,
            tip_links=background_node.get_node().get_parameter("tip_links").value,
        )

    @classmethod
    def start_in_background_thread(cls, *, chains: list[RootTipPair]) -> Thread:
        """
        Start an interactive marker node for the given kinematic chains in a daemon
        thread.

        :param chains: The kinematic chains to create a marker for.
        :return: The started daemon thread running the node.
        """
        thread = Thread(
            target=lambda: cls(chains=chains),
            daemon=True,
            name="interactive_marker",
        )
        thread.start()
        return thread

    def _initialize_markers(self) -> None:
        """
        Attempts to find kinematic structure entities and create markers for them.

        :raises WorldEntityNotFoundError: If entities cannot be found after all retries.
        """
        for chain in self.chains:
            root_body = self.giskard.world.get_kinematic_structure_entity_by_name(
                name=chain.root_link
            )
            tip_body = self.giskard.world.get_kinematic_structure_entity_by_name(
                name=chain.tip_link
            )
            kinematic_chain = KinematicChainMarker(
                root_link=chain.root_link,
                tip_link=chain.tip_link,
                root_body=root_body,
                tip_body=tip_body,
            )
            self.markers[kinematic_chain.name] = kinematic_chain

    def _setup_marker_server(self) -> None:
        """
        Set up the interactive marker server and register all markers.

        Creates the server, configures each marker with controls, and registers feedback
        callbacks.
        """
        self.server = InteractiveMarkerServer(
            background_node.get_node(), "cartesian_goals"
        )

        for marker in self.markers.values():
            marker.create_marker()
            self.server.insert(marker.interactive_marker_message)
            self.server.setCallback(marker.name, self.process_feedback)

        self.server.applyChanges()

    def cancel_running_motion(self) -> None:
        """
        Cancel the motion that still runs and wait until it ended.
        """
        if self.running_motion is None or self.running_motion.done():
            return
        self.giskard.initiator.cancel()
        self.running_motion.exception()

    @called_positionally
    def log_motion_failure(self, motion: Future) -> None:
        """
        Log the error a motion failed with, unless it was cancelled.

        :param motion: The motion that ended.
        """
        error = motion.exception()
        if error is None or isinstance(error, StatechartRunCancelledError):
            return
        background_node.get_node().get_logger().error(f"The motion failed: {error}")

    @called_positionally
    def process_feedback(self, feedback: InteractiveMarkerFeedback) -> None:
        """
        Process feedback from interactive markers when user interactions occur.

        When a marker is released (MOUSE_UP event), this method cancels the motion that
        still runs, and runs a motion with a timeout towards the new pose with Giskard.
        The marker is then reset to its default pose.

        :param feedback: The interactive marker feedback containing pose and event
            information.
        """
        if feedback.event_type != InteractiveMarkerFeedback.MOUSE_UP:
            return

        background_node.get_node().get_logger().info(
            f"Marker feedback received: {feedback.event_type}"
        )
        self.cancel_running_motion()

        kinematic_chain_marker = self.markers[feedback.marker_name]

        goal_transformation = (
            HomogeneousTransformationMatrix3Dimensional.from_xyz_quaternion(
                pos_x=feedback.pose.position.x,
                pos_y=feedback.pose.position.y,
                pos_z=feedback.pose.position.z,
                quat_x=feedback.pose.orientation.x,
                quat_y=feedback.pose.orientation.y,
                quat_z=feedback.pose.orientation.z,
                quat_w=feedback.pose.orientation.w,
                reference_frame=kinematic_chain_marker.tip_body,
            )
        )

        motion_statechart = Statechart(context=self.giskard.context)
        motion_statechart.add_nodes(
            nodes=[
                goal_transformation := CartesianPose(
                    kinematic_chain=KinematicChain(
                        root=kinematic_chain_marker.root_body,
                        tip=kinematic_chain_marker.tip_body,
                    ),
                    goal_pose=goal_transformation,
                ),
                motion_timeout := CountSeconds(seconds=self.motion_timeout_seconds),
            ]
        )
        motion_statechart.add_node(
            node=EndMotion.when_any_true(nodes=[goal_transformation, motion_timeout])
        )
        self.giskard.compile(statechart=motion_statechart)
        self.running_motion = self.motion_runner.submit(self.giskard.execute)
        self.running_motion.add_done_callback(self.log_motion_failure)

        # Reset marker pose
        kinematic_chain_marker.reset_pose()
        # Update marker in server
        self.server.insert(kinematic_chain_marker.interactive_marker_message)
        self.server.applyChanges()


@dataclass(kw_only=True)
class KinematicChainMarker:
    """
    Represents an interactive marker for a kinematic chain in RViz.

    This dataclass encapsulates all data and functionality needed to create and manage
    an interactive marker for a robot kinematic chain. It handles marker visualization,
    control setup (translation and rotation), and pose representation.
    """

    root_link: str
    """
    Name of the root link in the kinematic chain.
    """

    tip_link: str
    """
    Name of the tip/end-effector link in the kinematic chain.
    """

    root_body: KinematicStructureEntity
    """
    Kinematic structure entity representing the root body.
    """

    tip_body: KinematicStructureEntity
    """
    Kinematic structure entity representing the tip body.
    """

    marker_scale: float = 0.25
    """
    Scale of the interactive marker in meters.
    """

    marker_box_size: float = 0.175
    """
    Size of the marker box along each axis in meters.
    """

    marker_color_value: float = 0.5
    """
    RGB color value for the marker box (0.0 to 1.0).
    """

    marker_color_alpha: float = 0.5
    """
    Alpha transparency value for the marker box (0.0 to 1.0).
    """

    name: str = field(init=False)
    """
    Formatted name combining root and tip links.
    """

    interactive_marker_message: InteractiveMarker = field(init=False)
    """
    ROS InteractiveMarker message object.
    """

    def __post_init__(self) -> None:
        """
        Creates the name attribute and initializes an empty InteractiveMarker object.
        """
        self.name = f"{self.root_link}/{self.tip_link}"
        self.interactive_marker_message = InteractiveMarker()

    def create_marker(self) -> None:
        """
        Configure and create the interactive marker with all controls.

        Sets up marker frame, appearance (cube visualization), and movement and rotation
        controls for all axes.
        """
        self._setup_marker_properties()
        self._add_box_control()
        self._add_movement_controls()
        self._add_rotation_controls()

    def _setup_marker_properties(self) -> None:
        """
        Set up basic marker properties and appearance.
        """
        self.interactive_marker_message.header.frame_id = str(self.tip_body.name)
        self.interactive_marker_message.name = self.name
        self.interactive_marker_message.scale = self.marker_scale
        self.interactive_marker_message.pose.orientation.w = 1.0

    def _add_box_control(self) -> None:
        """
        Add the visual box control to the marker.
        """
        box_marker = Marker()
        box_marker.type = Marker.CUBE
        box_marker.scale.x = self.marker_box_size
        box_marker.scale.y = self.marker_box_size
        box_marker.scale.z = self.marker_box_size
        box_marker.color.r = self.marker_color_value
        box_marker.color.g = self.marker_color_value
        box_marker.color.b = self.marker_color_value
        box_marker.color.a = self.marker_color_alpha

        box_control = InteractiveMarkerControl()
        box_control.always_visible = True
        box_control.markers.append(box_marker)
        box_control.interaction_mode = InteractiveMarkerControl.MOVE_PLANE
        self.interactive_marker_message.controls.append(box_control)

    def _add_movement_controls(self) -> None:
        """
        Add translation controls for X, Y, Z axes.
        """
        self.add_control(
            name="move_x",
            interaction_mode=InteractiveMarkerControl.MOVE_AXIS,
            x=1.0,
            y=0.0,
            z=0.0,
            w=1.0,
        )
        self.add_control(
            name="move_y",
            interaction_mode=InteractiveMarkerControl.MOVE_AXIS,
            x=0.0,
            y=1.0,
            z=0.0,
            w=1.0,
        )
        self.add_control(
            name="move_z",
            interaction_mode=InteractiveMarkerControl.MOVE_AXIS,
            x=0.0,
            y=0.0,
            z=1.0,
            w=1.0,
        )

    def _add_rotation_controls(self) -> None:
        """
        Add rotation controls for X, Y, Z axes.
        """
        self.add_control(
            name="rotate_x",
            interaction_mode=InteractiveMarkerControl.ROTATE_AXIS,
            x=1.0,
            y=0.0,
            z=0.0,
            w=1.0,
        )
        self.add_control(
            name="rotate_y",
            interaction_mode=InteractiveMarkerControl.ROTATE_AXIS,
            x=0.0,
            y=1.0,
            z=0.0,
            w=1.0,
        )
        self.add_control(
            name="rotate_z",
            interaction_mode=InteractiveMarkerControl.ROTATE_AXIS,
            x=0.0,
            y=0.0,
            z=1.0,
            w=1.0,
        )

    def add_control(
        self,
        *,
        name: str,
        interaction_mode: int,
        x: float,
        y: float,
        z: float,
        w: float,
    ) -> None:
        """
        Add a single interactive marker control for translation or rotation.

        :param name: Identifier for the control (e.g., "move_x", "rotate_z")
        :param interaction_mode: InteractiveMarkerControl mode (MOVE_AXIS or
            ROTATE_AXIS)
        :param x: X component of the control orientation quaternion
        :param y: Y component of the control orientation quaternion
        :param z: Z component of the control orientation quaternion
        :param w: W component of the control orientation quaternion
        """
        control = InteractiveMarkerControl()
        control.name = name
        control.interaction_mode = interaction_mode
        control.orientation.w = w
        control.orientation.x = x
        control.orientation.y = y
        control.orientation.z = z
        self.interactive_marker_message.controls.append(control)

    def reset_pose(self) -> None:
        """
        Reset the marker pose to the default identity position and orientation.

        Sets position to origin and orientation to identity quaternion.
        """
        self.interactive_marker_message.pose.position.x = 0.0
        self.interactive_marker_message.pose.position.y = 0.0
        self.interactive_marker_message.pose.position.z = 0.0
        self.interactive_marker_message.pose.orientation.x = 0.0
        self.interactive_marker_message.pose.orientation.y = 0.0
        self.interactive_marker_message.pose.orientation.z = 0.0
        self.interactive_marker_message.pose.orientation.w = 1.0


def main(args: None = None) -> None:
    """
    Main entry point for the interactive marker ROS 2 node.

    Initializes the ROS 2 node, creates the InteractiveMarkerNode instance, logs a
    startup message, and keeps the node running until shutdown is requested.

    :param args: Optional command-line arguments (currently unused)
    """
    background_node.init_node("interactive_marker")
    node = InteractiveMarkerNode()
    background_node.get_node().get_logger().info("interactive marker server running")
    background_node.spinner_thread.join()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
