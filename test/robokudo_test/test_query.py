"""
Validate query gating and perception results through the ROS action interface.
"""

from __future__ import annotations

# %% Imports
import logging
import multiprocessing
from pathlib import Path

import py_trees
import pytest
import robokudo.cas
import robokudo.defs
import robokudo.descriptors.camera_configs.config_filereader_playback
import robokudo.descriptors.camera_configs.config_mongodb_playback
import robokudo.garden
import robokudo.idioms
import robokudo.io.file_reader_interface
import robokudo.io.storage_reader_interface
import robokudo.scripts.query_test_client
import robokudo.types.annotation
import robokudo.types.scene
import robokudo.utils.tree_execution
from action_msgs.msg import GoalStatus
from py_trees.blackboard import Blackboard
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from robokudo.annotators.collection_reader import CollectionReaderAnnotator
from robokudo.annotators.exceptions import QueryServerNotStarted
from robokudo.annotators.image_preprocessor import ImagePreprocessorAnnotator
from robokudo.annotators.plane import PlaneAnnotator
from robokudo.annotators.pointcloud_cluster_extractor import PointCloudClusterExtractor
from robokudo.annotators.pointcloud_crop import PointcloudCropAnnotator
from robokudo.annotators.query import GenerateQueryResult, QueryAnnotator
from robokudo.descriptors.factories.cr_descriptor_factory import (
    CollectionReaderDescriptorFactory,
)
from robokudo.identifier import BBIdentifier
from robokudo.pipeline import Pipeline
from robokudo.types.cv import ColorToDepthRatio


# %% Query execution
def query_simple_pipeline(
    *,
    node: Node,
    recording_directory: Path,
    duration_seconds: float,
    tick_rate: int = 5,
) -> tuple[Pipeline, py_trees.common.Status | None]:
    """
    Run a pipeline that waits for a query and then segments the clusters on the plane of
    the looping recording in *recording_directory*.

    :param duration_seconds: How long the pipeline may run at most.
    :param tick_rate: How often the pipeline is ticked per second.
    :return: The pipeline and its status once it ended or *duration_seconds* passed.
    """
    cr_fr_config = CollectionReaderDescriptorFactory.create_descriptor(
        camera="file_reader",
        loop=True,
        target_directory=recording_directory,
        color_to_depth_ratio=ColorToDepthRatio(horizontal=0.5, vertical=0.5),
    )

    # Restrict FOV of pointcloud to robustly get only one object
    pc_crop_config = PointcloudCropAnnotator.descriptor_type()
    pc_crop_config.parameters.minimum_x = -0.3
    pc_crop_config.parameters.maximum_x = 0.3

    seq = Pipeline("TestPipeline")
    seq.add_children(
        [
            robokudo.idioms.pipeline_init(),
            QueryAnnotator(),
            CollectionReaderAnnotator(descriptor=cr_fr_config),
            ImagePreprocessorAnnotator(name="ImagePreprocessor"),
            PointcloudCropAnnotator(descriptor=pc_crop_config),
            PlaneAnnotator(),
            PointCloudClusterExtractor(),
            GenerateQueryResult(),
        ]
    )

    tree_result = robokudo.utils.tree_execution.run_tree_once(
        tree=seq,
        node=node,
        max_iterations=round(duration_seconds * tick_rate),
        tick_rate=tick_rate,
    )

    return seq, tree_result


def serve_query_until_client_exits(
    *, client_process: multiprocessing.Process, poll_period_seconds: float = 0.1
) -> None:
    """
    Keep answering the requests of the query action server until *client_process* has
    exited, as a running RoboKudo does after its pipeline has finished a query.

    :param client_process: The process of the client that sent the query.
    :param poll_period_seconds: How long to wait for a request before checking whether
        the client is still running.
    """
    query_server = Blackboard().get(BBIdentifier.QUERY_SERVER)
    executor = SingleThreadedExecutor()
    executor.add_node(query_server)
    while client_process.is_alive():
        executor.spin_once(timeout_sec=poll_period_seconds)
    executor.remove_node(query_server)
    executor.shutdown()


# %% Query fixtures
@pytest.fixture
def tree_run(
    node: Node, cup_on_counter_directory: Path
) -> tuple[Pipeline, py_trees.common.Status | None]:
    """
    :return: The query pipeline and its status after it ran without receiving a query.
    """
    logging.debug("tree_run")
    return query_simple_pipeline(
        node=node, recording_directory=cup_on_counter_directory, duration_seconds=4.0
    )


# %% Query interface tests
class TestQueryInterface:
    """
    The query action interface of a running pipeline.
    """

    def test_query_annotator_returns_running(self, *, tree_run):
        seq, tree_result = tree_run

        # We are not sending a query just yet. So the QueryAnnotator should block indefinitely with RUNNING
        assert tree_result is py_trees.common.Status.RUNNING

    def test_query(self, *, node: Node, cup_on_counter_directory: Path) -> None:
        multiprocessing.set_start_method("spawn", force=True)

        logging.debug("Starting Client Process")
        client_timeout_seconds = 20.0
        client_results = multiprocessing.Queue()
        client_readiness = multiprocessing.Event()
        client_process = multiprocessing.Process(
            target=robokudo.scripts.query_test_client.main,
            kwargs={
                "timeout_seconds": client_timeout_seconds,
                "result": client_results,
                "readiness": client_readiness,
            },
        )
        client_process.start()
        assert client_readiness.wait(timeout=client_timeout_seconds)

        # Start the ActionServer/Query Interface PPT after its client is ready, and give
        # it as long as the client waits for it.
        seq, tree_result = query_simple_pipeline(
            node=node,
            recording_directory=cup_on_counter_directory,
            duration_seconds=client_timeout_seconds,
        )
        serve_query_until_client_exits(client_process=client_process)
        client_process.join()
        logging.debug("Process joined")

        # PPT with action server completed successfully
        assert tree_result is py_trees.common.Status.SUCCESS
        # The action client did not time out
        client_result = client_results.get()
        assert client_result["timed_out"] is False
        assert client_result["goal_status"] is GoalStatus.STATUS_SUCCEEDED
        assert len(client_result["goal_result"].res) == 1


# %% query annotator before initialise
def test_query_annotator_update_before_initialise_raises_query_server_not_started():
    """
    A query annotator ticked before it is initialised has no query action server to read
    queries from.
    """
    with pytest.raises(QueryServerNotStarted):
        QueryAnnotator().update()
