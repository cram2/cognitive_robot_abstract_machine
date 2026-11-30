"""
Analysis engine scheduling two perception task trees that share annotators.
"""

from __future__ import annotations

from py_trees.composites import Sequence

from robokudo.analysis_engine import AnalysisEngineInterface
from robokudo.annotators.collection_reader import CollectionReaderAnnotator
from robokudo.annotators.image_preprocessor import ImagePreprocessorAnnotator
from robokudo.annotators.testing import SlowAnnotator, EmptyAnnotator
from robokudo.descriptors.factories.cr_descriptor_factory import (
    CollectionReaderDescriptorFactory,
)
from robokudo.behaviours.clear_annotator_outputs import ClearAnnotatorOutputs
from robokudo.pipeline import Pipeline
from robokudo.tree_components.task_scheduler import IterativeTaskScheduler
from robokudo.utils.tree import add_children_to_parent
from robokudo.annotators.world_updating import WorldUpdatingAnnotator


class AnalysisEngine(AnalysisEngineInterface):
    """
    Runs two perception task trees that share annotators, scheduled by
    :class:`IterativeTaskScheduler`, and puts the objects they perceive into the world.
    """

    def name(self) -> str:
        return "job_scheduler"

    def implementation(self) -> Pipeline:
        """
        Create a pipeline which can schedule different perception tasks in a basic way.
        """
        kinect_config = CollectionReaderDescriptorFactory.create_descriptor(
            camera="kinect"
        )

        # Annotator definition
        collection_reader = CollectionReaderAnnotator(descriptor=kinect_config)
        image_preprocessor = ImagePreprocessorAnnotator()
        slow1 = SlowAnnotator(name="Slow1")
        slow2 = SlowAnnotator(name="Slow2")

        # Subtree construction
        # A subtree is tailored towards solving a specific perception task
        #
        # Please note that the same instance of annotators might be used in multiple trees.
        # The scheduler/planning will take care of maintaining the correct relationships for dynamic trees.
        tree1 = Sequence("Tree1", memory=True)
        tree2 = Sequence("Tree2", memory=True)
        add_children_to_parent(
            tree1,
            [collection_reader, image_preprocessor, slow1, slow2],
        )
        add_children_to_parent(
            tree2,
            [collection_reader, image_preprocessor, slow1],
        )

        # Pipeline creation
        seq = Pipeline("Pipeline")
        # The Job Scheduler needs to be the first child of a Sequence
        task_scheduling = Sequence("Task Scheduling", memory=True)
        task_scheduling.add_child(IterativeTaskScheduler(tree_list=[tree1, tree2]))

        seq.add_children(
            [
                ClearAnnotatorOutputs(),
                EmptyAnnotator(),
                task_scheduling,
                WorldUpdatingAnnotator(),
            ]
        )

        return seq
