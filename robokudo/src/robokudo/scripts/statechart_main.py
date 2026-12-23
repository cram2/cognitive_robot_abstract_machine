"""
Run an opt-in native RoboKudo analysis engine with ROS and perception viewers.
"""

from __future__ import annotations

# %% Imports

import argparse
import logging
import signal
import sys
from contextlib import ExitStack
from dataclasses import dataclass, field
from enum import StrEnum

import rclpy
from cramph.data_types import LifeCycleValue
from rclpy.signals import SignalHandlerOptions
from rclpy.utilities import remove_ros_args
from typing_extensions import TYPE_CHECKING

from robokudo.defs import LOGGING_IDENTIFIER_MAIN_EXECUTABLE, PACKAGE_NAME
from robokudo.statechart.process import StatechartRoboKudo
from robokudo.utils.logging_configuration import configure_logging
from robokudo.utils.module_loader import ModuleLoader

if TYPE_CHECKING:
    from types import FrameType


# %% Command-line options


class MainOption(StrEnum):
    """
    Native command options using RoboKudo's underscore-prefixed syntax.
    """

    ENGINE = "_ae"
    PACKAGE = "_ros_pkg"
    HEADLESS = "_headless"
    NO_ROS_IMAGES = "_no_ros_images"
    NO_OPEN3D = "_no3d"
    NODE_SUFFIX = "_nodesuffix"
    TICK_RATE = "_tickrate"
    WORLD_DISCOVERY_TIMEOUT = "_world_discovery_timeout"
    WORLD_FETCH_TIMEOUT = "_world_fetch_timeout"
    DEBUG = "_debugmode"
    CONTINUOUS = "_continuous"
    MANUAL = "_manual"
    ONCE = "_once"
    GRAPH = "_graph"


def parse_options(*, arguments: list[str]) -> argparse.Namespace:
    """
    Parse runner options after ROS arguments have been removed.

    :param arguments: Command-line arguments after the executable name.
    """
    parser = argparse.ArgumentParser(prefix_chars="_", description=__doc__)
    parser.add_argument(MainOption.ENGINE, default="statechart_rgbd_demo")
    parser.add_argument(MainOption.PACKAGE, default=PACKAGE_NAME)
    parser.add_argument(
        MainOption.HEADLESS,
        action="store_true",
        help="Disable OpenCV and Open3D windows. ROS image publication stays enabled.",
    )
    parser.add_argument(
        MainOption.NO_ROS_IMAGES,
        action="store_true",
        help="Disable the selected and per-annotator ROS image topics.",
    )
    parser.add_argument(MainOption.NO_OPEN3D, action="store_true")
    parser.add_argument(MainOption.NODE_SUFFIX, default="")
    parser.add_argument(MainOption.TICK_RATE, type=float, default=5.0)
    parser.add_argument(MainOption.WORLD_DISCOVERY_TIMEOUT, type=float, default=2.0)
    parser.add_argument(MainOption.WORLD_FETCH_TIMEOUT, type=float, default=300.0)
    parser.add_argument(MainOption.DEBUG, action="store_true")
    run_policy = parser.add_mutually_exclusive_group()
    run_policy.add_argument(
        MainOption.CONTINUOUS,
        action="store_true",
        default=True,
        help="Keep processing new frames automatically (default).",
    )
    run_policy.add_argument(
        MainOption.MANUAL,
        dest=MainOption.CONTINUOUS.lstrip("_"),
        action="store_false",
        help="Process one frame, then wait for Space to run again.",
    )
    run_policy.add_argument(
        MainOption.ONCE, action="store_true", help="Process one frame and exit."
    )
    parser.add_argument(MainOption.GRAPH, action="store_true")
    options = parser.parse_args(arguments)
    if not 0 < options.tickrate < float("inf"):
        parser.error(f"{MainOption.TICK_RATE} requires a finite positive frequency")
    return options


# %% ROS and executor lifecycle


@dataclass(kw_only=True)
class ShutdownSignalHandler:
    """
    Forward shutdown signals and remember requests received during ROS setup.
    """

    _process: StatechartRoboKudo | None = field(default=None, init=False)
    """
    The process that receives stop requests once it has been constructed.
    """

    _pending_stop: bool = field(default=False, init=False)
    """
    Whether a signal arrived before a process was available.
    """

    def __call__(self, signal_number: int, frame: FrameType | None) -> None:
        """
        Record a shutdown signal or forward it to the process.

        :param signal_number: Shutdown signal delivered by the operating system.
        :param frame: Interrupted Python frame, if available.
        """
        if self._process is None:
            self._pending_stop = True
            return
        self._process.request_stop()

    def bind_process(self, *, process: StatechartRoboKudo) -> None:
        """
        Forward any outstanding stop request and route subsequent signals.

        :param process: Process that should receive pending and future shutdown
            requests.
        """
        self._process = process
        if self._pending_stop:
            process.request_stop()
            self._pending_stop = False


def main() -> int:
    """
    Run the selected engine until shutdown or a requested single run ends.
    """
    options = parse_options(arguments=remove_ros_args(args=sys.argv)[1:])
    settings_path = ModuleLoader.get_module_path(module_name=PACKAGE_NAME)
    configure_logging(
        logging_config_file_name=str(settings_path / "logging_levels.yaml")
    )
    logger = logging.getLogger(LOGGING_IDENTIFIER_MAIN_EXECUTABLE)
    shutdown_handler = ShutdownSignalHandler()

    with ExitStack() as cleanup:
        for signal_number in (signal.SIGINT, signal.SIGTERM):
            previous_handler = signal.signal(signal_number, shutdown_handler)
            cleanup.callback(signal.signal, signal_number, previous_handler)
        rclpy.init(args=sys.argv, signal_handler_options=SignalHandlerOptions.NO)
        cleanup.callback(rclpy.try_shutdown)
        node = rclpy.create_node(PACKAGE_NAME + options.nodesuffix)
        cleanup.callback(node.destroy_node)
        if options.debugmode:
            node.get_logger().set_level(rclpy.logging.LoggingSeverity.DEBUG)
            logger.setLevel(logging.DEBUG)

        descriptor = ModuleLoader().load_statechart_engine(
            ros_package_name=options.ros_pkg, module_name=options.ae
        )
        robokudo = StatechartRoboKudo(
            node=node,
            analysis_engine=descriptor,
            world_discovery_timeout=options.world_discovery_timeout,
            world_fetch_timeout=options.world_fetch_timeout,
            tick_rate=options.tickrate,
            include_gui=not options.headless,
            publish_ros_images=not options.no_ros_images,
            enable_open3d=not options.no3d,
            continuous=options.continuous,
            once=options.once,
        )

        cleanup.callback(robokudo.close)
        shutdown_handler.bind_process(process=robokudo)

        statechart = robokudo.start()
        if options.graph:
            statechart.visualize()
        logger.info("Running native RoboKudo engine %s", options.ae)
        outcome = robokudo.run()
        return int(outcome is not None and outcome != LifeCycleValue.SUCCEEDED)


if __name__ == "__main__":
    sys.exit(main())
