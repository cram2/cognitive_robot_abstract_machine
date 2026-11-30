"""
Tests of the query annotators and the query action server of RoboKudo.
"""

from __future__ import annotations

# %% Imports
import logging


from robokudo.types.cv import ColorToDepthRatio
from robokudo.descriptors.factories.cr_descriptor_factory import (
    CollectionReaderDescriptorFactory,
)
import multiprocessing
import threading
from pathlib import Path

import py_trees
import pytest

from action_msgs.msg import GoalStatus

import robokudo.common_analysis_structure
import robokudo.defs
import robokudo.descriptors.camera_configs.config_filereader_playback
import robokudo.descriptors.camera_configs.config_mongodb_playback
import robokudo.garden
import robokudo.idioms
import robokudo.io.file_reader_interface
import robokudo.io.storage_reader_interface
import robokudo.types.annotation
import robokudo.types.scene
import robokudo.utils.tree_execution
from robokudo.annotators.collection_reader import CollectionReaderAnnotator
from robokudo.annotators.image_preprocessor import ImagePreprocessorAnnotator
from robokudo.annotators.plane import PlaneAnnotator
from robokudo.annotators.pointcloud_cluster_extractor import PointCloudClusterExtractor
from robokudo.annotators.pointcloud_crop import PointcloudCropAnnotator
from robokudo.annotators.exceptions import QueryServerNotStarted
from robokudo.annotators.query import QueryAnnotator, GenerateQueryResult
from robokudo.pipeline import Pipeline

import robokudo.scripts.query_test_client


# %% Query execution
class QueryWorkerThread(threading.Thread):
    def __init__(self, node, recording_directory: Path):
        threading.Thread.__init__(self)
        self.node = node
        self.recording_directory = recording_directory
        self.result = None

    def run(self):
        self.result = query_simple_pipeline(self.node, self.recording_directory)


def query_simple_pipeline(node, recording_directory: Path):
    """
    Run a pipeline that waits for a query and then segments the clusters on the plane of
    the looping recording in *recording_directory*.

    :return: The pipeline and its status after at most 20 ticks.
    """
    cr_fr_config = CollectionReaderDescriptorFactory.create_descriptor(
        camera="file_reader",
        loop=True,
        target_dir=recording_directory,
        color_to_depth_ratio=ColorToDepthRatio(horizontal=0.5, vertical=0.5),
    )

    # Restrict FOV of pointcloud to robustly get only one object
    pc_crop_config = PointcloudCropAnnotator.Descriptor()
    pc_crop_config.parameters.min_x = -0.3
    pc_crop_config.parameters.max_x = 0.3

    seq = Pipeline("TestPipeline")
    seq.add_children(
        [
            robokudo.idioms.pipeline_init(),
            QueryAnnotator(),
            CollectionReaderAnnotator(descriptor=cr_fr_config),
            ImagePreprocessorAnnotator("ImagePreprocessor"),
            PointcloudCropAnnotator(descriptor=pc_crop_config),
            PlaneAnnotator(),
            PointCloudClusterExtractor(),
            GenerateQueryResult(),
        ]
    )

    tree_result = robokudo.utils.tree_execution.run_tree_once(
        tree=seq, node=node, max_iterations=20, tick_rate=5
    )

    return seq, tree_result


# %% Query fixtures
@pytest.fixture
def tree_run(node, cup_on_counter_directory: Path):
    logging.debug("tree_run")
    return query_simple_pipeline(node, cup_on_counter_directory)


# %% Query interface tests
class TestQueryInterface:
    """
    The query action interface of a running pipeline.
    """

    def test_query_annotator_returns_running(self, *, tree_run):
        seq, tree_result = tree_run

        # We are not sending a query just yet. So the QueryAnnotator should block indefinitely with RUNNING
        assert tree_result is py_trees.common.Status.RUNNING

    def test_query(self, *, node, cup_on_counter_directory: Path):
        # seq, tree_result = query_simple_pipeline(node)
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

        logging.debug("Starting QueryWorker Thread")
        # Start the ActionServer/Query Interface PPT after its client is ready.
        worker_thread = QueryWorkerThread(node, cup_on_counter_directory)
        worker_thread.start()

        worker_thread.join()
        logging.debug("Thread joined")
        seq, tree_result = worker_thread.result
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
