"""
Runs Giskard as a ROS node that simulates DAiSy in place, without hardware.
"""

from __future__ import annotations

import argparse

from rclpy.node import Node

from giskardpy.middleware.ros2.giskard import Giskard
from giskardpy.middleware.ros2.scripts.iai_robots.daisy.configs import (
    DAiSyInteractiveMarkerChain,
)
from giskardpy.middleware.ros2.scripts.tools.interactive_marker import (
    InteractiveMarkerNode,
)
from giskardpy.qp.qp_controller_config import QPControllerConfig
from semantic_digital_twin.robots.daisy import DAiSy
from semantic_digital_twin.specifications.robots import RobotSpecification
from semantic_digital_twin.specifications.worlds import WorldSpecification


def create_giskard(node: Node) -> Giskard:
    """
    Build a Giskard that simulates DAiSy, described by the file its robot class
    declares.

    :param node: The node Giskard runs on, unused because the robot is described by a
        file.
    """
    return Giskard.standalone(
        world_source=WorldSpecification(
            robots=[
                RobotSpecification.specify_real_robot(semantic_annotation_type=DAiSy)
            ]
        ),
        qp_controller_config=QPControllerConfig(target_frequency=33),
    )


def create_giskard_with_interactive_markers(node: Node) -> Giskard:
    """
    Build the Giskard :func:`create_giskard` builds and start the interactive marker
    server that moves DAiSy's grippers through it from RViz.

    :param node: The node Giskard runs on.
    """
    giskard = create_giskard(node)
    InteractiveMarkerNode.start_in_background_thread(
        chains=[chain.value for chain in DAiSyInteractiveMarkerChain]
    )
    return giskard


def main() -> None:
    """
    Run the Giskard :func:`create_giskard` builds as a ros node until ROS shuts down,
    with the interactive markers if ``--interactive-marker`` is given.
    """
    parser = argparse.ArgumentParser(description="DAiSy Giskard standalone controller.")
    parser.add_argument(
        "--interactive-marker",
        action="store_true",
        help="Also start the interactive marker server for Cartesian control via RViz.",
    )
    # parse_known_args ignores ROS 2 arguments (--ros-args ...) that argparse does not know about.
    args, _ = parser.parse_known_args()
    if args.interactive_marker:
        Giskard.launch(create_giskard=create_giskard_with_interactive_markers)
    else:
        Giskard.launch(create_giskard=create_giskard)


if __name__ == "__main__":
    main()
