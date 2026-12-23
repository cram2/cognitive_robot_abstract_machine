"""
Run the selected RoboKudo analysis engine with ROS and visualization services.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from datetime import timedelta
from threading import Thread

import rclpy
import rclpy.impl.logging_severity
import rclpy.logging
from py_trees.blackboard import Blackboard
from rclpy.executors import MultiThreadedExecutor
from rclpy.parameter import Parameter

# %% Imports
from semantic_digital_twin.adapters.ros.node_registry import ROSNodeRegistry

# RoboKudo imports
from robokudo.annotators.query import QueryActionServer
from robokudo.defs import LOGGING_IDENTIFIER_MAIN_EXECUTABLE, PACKAGE_NAME
from robokudo.identifier import BBIdentifier
from robokudo.process import RoboKudo
from robokudo.utils.logging_configuration import configure_logging
from robokudo.utils.module_loader import ModuleLoader
from robokudo.vis.cv_visualizer import CVVisualizer
from robokudo.vis.ros_visualizer import AllAnnotatorROSVisualizer, SharedROSVisualizer

# Silence some TensorFlow GPU logs if needed
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"


def main() -> None:
    """
    Entry point for the RoboKudo system, setting up ROS, parsing arguments, loading the
    requested Analysis Engine, and spinning the ROS executors.
    """
    # 1. Parse CLI arguments (prefix_chars='_'):
    parser = argparse.ArgumentParser(prefix_chars="_")
    parser.add_argument(
        "_ae",
        dest="ae",
        type=str,
        nargs="?",
        const=1,
        default="demo",
        help="Analysis Engine to run (module name in descriptors/analysis_engines/).",
    )
    parser.add_argument(
        "_ros_pkg",
        dest="ros_pkg",
        type=str,
        nargs="?",
        const=1,
        default=PACKAGE_NAME,
        help="ROS package name containing the AE (default: robokudo).",
    )
    parser.add_argument(
        "_headless", action="store_true", help="If set, runs without a GUI."
    )
    parser.set_defaults(headless=False)
    parser.add_argument(
        "_no3d",
        action="store_true",
        help=(
            "If set, runs the GUI without the Open3D viewer, keeping the OpenCV and "
            "ROS visualizers. Use this if the Open3D viewer crashes in your display "
            "environment."
        ),
    )
    parser.set_defaults(no3d=False)
    parser.add_argument(
        "_nodesuffix",
        dest="nodesuffix",
        type=str,
        nargs="?",
        const=1,
        default="",
        help="A suffix to add to the ROS node name.",
    )
    parser.add_argument(
        "_tickrate",
        dest="tickrate",
        type=int,
        nargs="?",
        const=1,
        default=5,
        help="Rate (Hz) to tick the Behavior Tree.",
    )
    parser.add_argument(
        "_world_discovery_timeout",
        dest="world_discovery_timeout",
        type=float,
        default=RoboKudo.world_discovery_timeout.total_seconds(),
        help=(
            "Seconds to look for a process serving a shared world, such as Giskard, "
            "before perceiving into a world of its own."
        ),
    )
    parser.add_argument(
        "_world_fetch_timeout",
        dest="world_fetch_timeout",
        type=float,
        default=RoboKudo.world_fetch_timeout.total_seconds(),
        help="Seconds the process serving a shared world may take to send it.",
    )
    parser.add_argument(
        "_failure_reports",
        action="store_true",
        help=(
            "If set, keeps the recent camera frames, log lines and failures, and writes "
            "a failure report to send to the developers the first time each failure "
            "happens, when the key r is pressed in a pipeline window, and when the "
            "service ~/create_failure_report is called."
        ),
    )
    parser.set_defaults(failure_reports=False)
    parser.add_argument(
        "_failure_report_database",
        dest="failure_report_database",
        default=None,
        help=(
            "The SQLAlchemy URL of a database to add every failure report to, such as "
            "sqlite:///failure_reports.sqlite, so that failures can be searched by "
            "exception, file or commit; only with _failure_reports."
        ),
    )
    parser.add_argument(
        "_debugmode",
        action="store_true",
        help="If set, the rcply root logger will be set to DEBUG log level which will yield many ROS-related debug messages.",
    )
    parser.set_defaults(debugmode=False)
    args = parser.parse_args()

    # 2. Initialize RCL
    rclpy.init(args=sys.argv)

    if args.debugmode:
        rclpy.logging.set_logger_level(
            "", rclpy.impl.logging_severity.LoggingSeverity.DEBUG
        )

    # 3. Logging setup
    logger = logging.getLogger(LOGGING_IDENTIFIER_MAIN_EXECUTABLE)

    log_cfg_file = (
        ModuleLoader.get_module_path(module_name=PACKAGE_NAME) / "logging_levels.yaml"
    )
    configure_logging(logging_config_file_name=str(log_cfg_file))

    # 4. Create a main ROS node
    node_name = PACKAGE_NAME + args.nodesuffix
    node_registry = ROSNodeRegistry()
    node1 = rclpy.create_node(
        node_name,
        parameter_overrides=[
            Parameter(
                "default_snapshot_stream", rclpy.parameter.Parameter.Type.BOOL, True
            ),
            Parameter(
                "default_snapshot_period", rclpy.parameter.Parameter.Type.DOUBLE, 2.0
            ),
        ],
    )
    node_registry.register(node=node1)
    logger.info(f"Created node: {node_name}")

    # 5. Create any action servers or supporting nodes
    query_action_server = QueryActionServer(name="query")
    blackboard = Blackboard()
    blackboard.set(BBIdentifier.QUERY_SERVER, query_action_server)
    blackboard.set(
        BBIdentifier.QUERY_SERVER_IN_PIPELINE, False
    )  # Ownership in Pipeline has to be declared first

    # 6. Serve the action server in a separate thread
    executor_asrv = (
        MultiThreadedExecutor()
    )  # Necessary to handle long-running goals AND incoming preempts

    executor_asrv.add_node(query_action_server)

    def spin_executor(exec_: rclpy.Executor) -> None:
        try:
            exec_.spin()
        except KeyboardInterrupt:
            pass

    thread_asrv = Thread(target=spin_executor, args=(executor_asrv,), daemon=True)
    thread_asrv.start()

    # 7. Dynamically load the requested Analysis Engine (AE) using the **refactored** ModuleLoader
    loader = ModuleLoader()
    logger.info(f"Loading AE '{args.ae}' from package '{args.ros_pkg}'...")
    loaded_ae = loader.load_ae(ros_package_name=args.ros_pkg, module_name=args.ae)

    # 8. Create RoboKudo, which serves the main node and joins the world another
    #    process shares if one does
    robokudo = RoboKudo(
        node=node1,
        analysis_engine=loaded_ae,
        world_discovery_timeout=timedelta(seconds=args.world_discovery_timeout),
        world_fetch_timeout=timedelta(seconds=args.world_fetch_timeout),
        publishes_own_world=True,
        reports_failures=args.failure_reports,
        failure_report_database_address=args.failure_report_database,
    )

    # 9. Build the Behavior Tree of the loaded AE
    visualizer_types = None
    if args.no3d:
        visualizer_types = [
            CVVisualizer,
            SharedROSVisualizer,
            AllAnnotatorROSVisualizer,
        ]
    robokudo.start(include_gui=not args.headless, visualizer_types=visualizer_types)

    try:
        # 10. Start ticking the Behavior Tree
        robokudo.run(tick_rate=args.tickrate)
    except KeyboardInterrupt:
        logger.info("Keyboard interrupt received; shutting down.")
    finally:
        # 11. Stop sharing the world and serving the main node, then shutdown the
        #     action server executor cleanly
        robokudo.close()
        executor_asrv.shutdown()

        # 12. Wait for shutdown
        thread_asrv.join()

        # 13. Clean up nodes
        node_registry.clear(expected_node=node1)
        node1.destroy_node()
        query_action_server.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
