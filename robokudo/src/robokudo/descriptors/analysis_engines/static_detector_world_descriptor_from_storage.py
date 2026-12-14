"""
Analysis engine detecting the objects a world descriptor places in camera data replayed
from MongoDB.
"""

from __future__ import annotations

import robokudo.analysis_engine
import robokudo.behaviours.clear_errors
import robokudo.descriptors.camera_configs.config_mongodb_playback
import robokudo.idioms
import robokudo.io.storage_reader_interface
from robokudo.annotators.collection_reader import CollectionReaderAnnotator
from robokudo.annotators.image_preprocessor import ImagePreprocessorAnnotator
from robokudo.annotators.location import LocationAnnotator
from robokudo.annotators.object_hypothesis_visualizer import ObjectHypothesisVisualizer
from robokudo.annotators.static_object_detector import (
    StaticObjectDetectorAnnotator,
    StaticObjectMode,
)
from robokudo.annotators.world_descriptor_bootstrap import (
    WorldDescriptorBootstrapAnnotator,
)
from robokudo.descriptors.factories.cr_descriptor_factory import (
    CollectionReaderDescriptorFactory,
)
from robokudo.annotators.world_updating import WorldUpdatingAnnotator


class AnalysisEngine(robokudo.analysis_engine.AnalysisEngineInterface):
    """
    Detects the cereal and milk the ``world_iai_kitchen20`` world descriptor places in
    camera data replayed from MongoDB, and puts them into the world.
    """

    def name(self):
        return "static_detector_world_descriptor_from_storage"

    def implementation(self):
        """
        :return: A pipeline that replays camera data from MongoDB, loads the
            ``world_iai_kitchen20`` world descriptor and detects its cereal and milk.
        """
        cr_storage_config = CollectionReaderDescriptorFactory.create_descriptor(
            camera="mongo"
        )

        bootstrap = WorldDescriptorBootstrapAnnotator.descriptor_type()
        bootstrap.parameters.world_descriptor_name = "world_iai_kitchen20"

        sod = StaticObjectDetectorAnnotator.descriptor_type()
        sod.parameters.mode = StaticObjectMode.WORLD_DESCRIPTOR
        sod.parameters.class_names = ["cereal", "milk"]
        sod.parameters.create_bounding_box_annotation = True
        sod.parameters.create_pose_annotation = True

        oh_vis = ObjectHypothesisVisualizer.descriptor_type()
        oh_vis.parameters.visualize_full_cloud = True

        seq = robokudo.pipeline.Pipeline("StoragePipeline")
        seq.add_children(
            [
                robokudo.idioms.pipeline_init(),
                CollectionReaderAnnotator(descriptor=cr_storage_config),
                WorldDescriptorBootstrapAnnotator(descriptor=bootstrap),
                ImagePreprocessorAnnotator(name="ImagePreprocessor"),
                StaticObjectDetectorAnnotator(descriptor=sod),
                ObjectHypothesisVisualizer(descriptor=oh_vis),
                WorldUpdatingAnnotator(),
            ]
        )
        return seq
