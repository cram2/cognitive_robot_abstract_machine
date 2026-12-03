#!/usr/bin/env python
"""
Runs Giskard as a ROS node that simulates GARMI in place, without hardware.
"""

import argparse

from semantic_digital_twin.adapters.ros import background_node
from giskardpy.middleware.ros2.giskard import Giskard
from giskardpy.middleware.ros2.scripts.other_robots.garmi.configs import (
    GarmiInteractiveMarkerChain,
)
from giskardpy.middleware.ros2.scripts.tools.interactive_marker import (
    InteractiveMarkerNode,
)
from giskardpy.qp.qp_controller_config import QPControllerConfig
from semantic_digital_twin.specifications.worlds import WorldSpecification
from semantic_digital_twin.robots.garmi import Garmi
from semantic_digital_twin.specifications.robots import RobotSpecification


def main() -> None:
    """
    Run the GARMI Giskard as a ROS node until ROS shuts down; ``--interactive-marker``
    also starts the interactive marker server for Cartesian control in RViz.
    """
    parser = argparse.ArgumentParser(description="GARMI Giskard standalone controller.")
    parser.add_argument(
        "--interactive-marker",
        action="store_true",
        help="Also start the interactive marker server for Cartesian control via RViz.",
    )
    # parse_known_args ignores ROS 2 arguments (--ros-args ...) that argparse does not know about.
    args, _ = parser.parse_known_args()

    background_node.init_node("giskard")

    giskard = Giskard.standalone(
        world_source=WorldSpecification(
            robots=[
                RobotSpecification.specify_real_robot(semantic_annotation_type=Garmi)
            ]
        ),
        qp_controller_config=QPControllerConfig(target_frequency=20),
    )

    if args.interactive_marker:
        InteractiveMarkerNode.start_in_background_thread(
            chains=[chain.value for chain in GarmiInteractiveMarkerChain]
        )

    giskard.live()


if __name__ == "__main__":
    main()
