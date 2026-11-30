"""
Tests for routing zero-shot classifications of whole images and object hypotheses into
the common analysis structure, independent of the model that classifies them.
"""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image
from py_trees.common import Status

from robokudo.annotators.zero_shot_classification_annotator import (
    ZeroShotClassificationAnnotator,
)
from robokudo.common_analysis_structure import CommonAnalysisStructureViews
from robokudo.pipeline import Pipeline
from robokudo.types.annotation import Classification
from robokudo.types.scene import ObjectHypothesis

from ._color_scenes import (
    COLOR_BY_WORD,
    COLOR_VOCABULARY,
    hypothesis_classifications,
    object_hypothesis,
    rgb,
    solid_image,
    two_color_scene,
)

pytestmark = pytest.mark.usefixtures("annotator_output_buffer")

# %% channel mean classifier


class ChannelMeanClassificationAnnotator(ZeroShotClassificationAnnotator):
    """
    Ranks each color word of the vocabulary by how strongly the image shows the color it
    names.
    """

    def classify(self, *, images: list[Image.Image]) -> list[list[Classification]]:
        return [self._rank_colors(np.asarray(image)) for image in images]

    def _rank_colors(self, image: np.ndarray) -> list[Classification]:
        """
        :return: The kept classifications of one image, the most confident first.
        """
        mean_color = image.reshape(-1, 3).mean(axis=0) / 255.0
        classifications = [
            Classification(
                source=self.get_class_name(),
                classname=word,
                confidence=float(mean_color @ (rgb(COLOR_BY_WORD[word]) / 255.0)),
            )
            for word in self.descriptor.parameters.vocabulary
        ]
        classifications.sort(
            key=lambda classification: classification.confidence, reverse=True
        )
        return classifications[: self.descriptor.parameters.save_top_k]


def _color_descriptor() -> ZeroShotClassificationAnnotator.Descriptor:
    """
    :return: A descriptor classifying against the color vocabulary.
    """
    descriptor = ZeroShotClassificationAnnotator.Descriptor()
    descriptor.parameters.vocabulary = COLOR_VOCABULARY
    descriptor.parameters.save_top_k = len(COLOR_VOCABULARY)
    return descriptor


def _object_hypothesis_descriptor() -> ZeroShotClassificationAnnotator.Descriptor:
    descriptor = _color_descriptor()
    descriptor.parameters.analysis_scope = ObjectHypothesis
    return descriptor


def _annotator_in_pipeline(
    descriptor: ZeroShotClassificationAnnotator.Descriptor, color_image: np.ndarray
) -> ChannelMeanClassificationAnnotator:
    """
    :return: An annotator whose common analysis structure holds the given color image.
    """
    annotator = ChannelMeanClassificationAnnotator(
        name="ChannelMeanClassificationAnnotator", descriptor=descriptor
    )
    pipeline = Pipeline("Sequence")
    pipeline.add_child(annotator)
    pipeline.setup()
    annotator.get_common_analysis_structure().set(
        view_name=CommonAnalysisStructureViews.COLOR_IMAGE, value=color_image
    )
    return annotator


def _scene_classifications(
    annotator: ZeroShotClassificationAnnotator,
) -> list[Classification]:
    """
    :return: The classifications the annotator put into its common analysis structure
        for the whole scene.
    """
    return annotator.get_common_analysis_structure().filter_annotations_by_type(
        type_to_include=Classification
    )


def _classnames(classifications: list[Classification]) -> list[str]:
    return [classification.classname for classification in classifications]


# %% scene scope


def test_scene_scope_adds_the_image_classifications_to_the_common_analysis_structure():
    """
    In scene scope, the common analysis structure gets the classifications of the whole
    color image.
    """
    color = COLOR_BY_WORD["green"]
    annotator = _annotator_in_pipeline(_color_descriptor(), solid_image(color))

    status = annotator.compute()

    assert status == Status.SUCCESS
    assert _classnames(_scene_classifications(annotator)) == _classnames(
        annotator.classify(images=[Image.fromarray(solid_image(rgb(color)))])[0]
    )


def test_images_are_classified_in_rgb_channel_order():
    """
    The common analysis structure color image is stored in BGR channel order;
    classifiers receive it in RGB.
    """
    annotator = _annotator_in_pipeline(
        _color_descriptor(), solid_image(COLOR_BY_WORD["red"])
    )

    annotator.compute()

    assert _scene_classifications(annotator)[0].classname == "red"


# %% object hypothesis scope


def test_object_hypothesis_scope_classifies_each_hypothesis_by_its_region():
    annotator = _annotator_in_pipeline(
        _object_hypothesis_descriptor(), two_color_scene()
    )
    red_object = object_hypothesis(x=0, y=0, width=10, height=10)
    blue_object = object_hypothesis(x=30, y=0, width=10, height=10)
    annotator.get_common_analysis_structure().annotations.extend(
        [red_object, blue_object]
    )

    status = annotator.compute()

    assert status == Status.SUCCESS
    assert hypothesis_classifications(red_object)[0].classname == "red"
    assert hypothesis_classifications(blue_object)[0].classname == "blue"


def test_object_hypothesis_scope_skips_hypotheses_rejected_by_filter():
    """
    In object hypothesis scope, a hypothesis the filter rejects gets no classification.
    """
    descriptor = _object_hypothesis_descriptor()
    rejected_object = object_hypothesis(x=0, y=0, width=10, height=10)
    descriptor.parameters.filter_fn = lambda hypothesis: (
        hypothesis is not rejected_object
    )
    annotator = _annotator_in_pipeline(descriptor, two_color_scene())
    accepted_object = object_hypothesis(x=30, y=0, width=10, height=10)
    annotator.get_common_analysis_structure().annotations.extend(
        [rejected_object, accepted_object]
    )

    annotator.compute()

    assert hypothesis_classifications(rejected_object) == []
    assert len(hypothesis_classifications(accepted_object)) == (
        descriptor.parameters.save_top_k
    )


def test_object_hypothesis_scope_without_hypotheses_adds_nothing():
    annotator = _annotator_in_pipeline(
        _object_hypothesis_descriptor(), two_color_scene()
    )

    status = annotator.compute()

    assert status == Status.SUCCESS
    assert annotator.get_common_analysis_structure().annotations == []


# %% unsupported scope


def test_unsupported_analysis_scope_fails():
    descriptor = _color_descriptor()
    descriptor.parameters.analysis_scope = CommonAnalysisStructureViews.DEPTH_IMAGE
    annotator = _annotator_in_pipeline(descriptor, solid_image(COLOR_BY_WORD["red"]))

    assert annotator.compute() == Status.FAILURE
