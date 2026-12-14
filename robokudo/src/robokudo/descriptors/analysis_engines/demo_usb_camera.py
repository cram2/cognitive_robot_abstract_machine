"""
Analysis engine for demonstrating USB camera integration.

This module provides an analysis engine that demonstrates how to read and process
video data from various sources using OpenCV, including:
- USB webcams
- Video files
- Image files
- Network video streams

The pipeline implements basic video capture and visualization functionality,
serving as a starting point for more complex video processing applications.

.. note::
    The default configuration uses a USB webcam (device 0), but can be easily
    modified to use other video sources by changing the device parameter.
"""

# %% Imports
from robokudo.analysis_engine import AnalysisEngineInterface
from robokudo.datastructures.annotator_parameters import AnnotatorPredefinedParameters

from robokudo.annotators.collection_reader import CollectionReaderAnnotator
from robokudo.annotators.object_hypothesis_visualizer import ObjectHypothesisVisualizer

from robokudo.idioms import pipeline_init
from robokudo.pipeline import Pipeline
from robokudo.descriptors.factories.cr_descriptor_factory import (
    CollectionReaderDescriptorFactory,
)
from robokudo.annotators.world_updating import WorldUpdatingAnnotator


# %% Analysis engine
class AnalysisEngine(AnalysisEngineInterface):
    """
    Analysis engine for basic video capture and visualization.

    This class implements a simple pipeline for reading video data from various
    sources and visualizing it. It supports multiple input sources through OpenCV's
    video capture interface.

    Supported input sources:
    - USB webcams (default)
    - Local video files (e.g., .webm, .mp4)
    - Image files (e.g., .jpg, .png)
    - Network video streams (via URL)

    .. note::
        The pipeline is configured to loop once through the input source by default.
        This can be modified using the loop_mode parameter in the camera config.
    """

    def name(self) -> str:
        """
        Get the name of the analysis engine.

        :return: The name identifier of this analysis engine
        """
        return "demo_usb_camera"

    def implementation(self) -> Pipeline:
        """
        Create a pipeline that captures and visualizes video through OpenCV.

        Set the local ``device`` value to select a camera, file, or network stream::

            device = 0  # USB camera index
            device = "/path/to/video.webm"
            device = "/path/to/image.jpg"
            device = "https://example.com/video.gif"
        """
        AnnotatorPredefinedParameters().global_with_depth = False
        device = 0

        cv_config = CollectionReaderDescriptorFactory.create_descriptor(
            camera="opencv",
            device=device,
            loop_mode=1,
        )

        seq = Pipeline("RWPipeline")
        seq.add_children(
            [
                pipeline_init(),
                CollectionReaderAnnotator(descriptor=cv_config),
                ObjectHypothesisVisualizer(),
                WorldUpdatingAnnotator(),
            ]
        )
        return seq
