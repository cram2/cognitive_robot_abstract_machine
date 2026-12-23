"""
Open-vocabulary object detection with optional Segment Anything masks.
"""

# %% Imports
from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import IntEnum, StrEnum
from timeit import default_timer

import cv2
import numpy
import py_trees
import torch
from krrood_image.color import Color, NamedColor
from transformers import Owlv2ForObjectDetection, Owlv2Processor
from transformers.models.owlv2.modeling_owlv2 import Owlv2ObjectDetectionOutput
from typing_extensions import TYPE_CHECKING
from ultralytics import SAM as SegmentAnythingModel

import robokudo.annotators.core
import robokudo.types
import robokudo.types.annotation
import robokudo.types.scene
import robokudo.utils.annotator_helper
import robokudo.utils.cv_helper
from robokudo.cas import CASViews
from robokudo.datastructures.annotator_descriptor import AnnotatorDescriptor
from robokudo.datastructures.annotator_parameters import AnnotatorParameters
from robokudo.types.scene import ObjectHypothesis
from robokudo.utils.error_handling import catch_and_raise_to_blackboard

if TYPE_CHECKING:
    import numpy.typing as numpy_typing

logger = logging.getLogger(__name__)


# %% Detection and segmentation values


class DetectionResultField(StrEnum):
    """
    Fields returned by the object detection postprocessor.
    """

    BOXES = "boxes"
    """
    Detected bounding boxes.
    """

    SCORES = "scores"
    """
    Detection confidence scores.
    """

    LABELS = "labels"
    """
    Indices of the matching text labels.
    """


class SegmentPromptLabel(IntEnum):
    """
    Labels for segmentation prompts.
    """

    FOREGROUND = 1
    """
    Mark a prompt as belonging to the foreground.
    """


# %% Bounding-box labels


def get_box_text(object_hypothesis: ObjectHypothesis) -> str:
    """
    Label a hypothesis with its most confident classification or ROI identifier.

    :param object_hypothesis: Hypothesis whose classifications determine the label.
    :return: Identifier, class name, and confidence, or an identifier-only label.
    """
    maximum_confidence = -1
    best_classification = None

    for annotation in object_hypothesis.annotations:
        if isinstance(annotation, robokudo.types.annotation.Classification):
            if annotation.confidence > maximum_confidence:
                maximum_confidence = annotation.confidence
                best_classification = annotation

    if best_classification is None:
        return f"ROI-{object_hypothesis.id}"
    else:
        return f"{object_hypothesis.id}: {best_classification.classname}, {best_classification.confidence:.2f}"


# %% Detection of a fixed set of classes


class FixedClassOwlv2(Owlv2ForObjectDetection):
    """
    An OWLv2 detector that always looks for the same classes, whose text it encodes only
    once.
    """

    class_embeddings: torch.Tensor
    """
    The normalized text embedding of each class, one class per row.
    """

    def set_classes(
        self, *, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> None:
        """
        Encode the classes to look for.

        :param input_ids: The tokens of the text of each class, one class per row.
        :param attention_mask: Which of the tokens are no padding.
        """
        with torch.no_grad():
            embeddings = self.owlv2.get_text_features(
                input_ids=input_ids, attention_mask=attention_mask
            ).pooler_output
        self.class_embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)

    def forward(self, *, pixel_values: torch.Tensor) -> Owlv2ObjectDetectionOutput:
        """
        :param pixel_values: The preprocessed images.
        :return: The box each image patch predicts and how well it matches each class.
        """
        feature_map = self.image_embedder(pixel_values=pixel_values)[0]
        image_count, rows, columns, feature_size = feature_map.shape
        image_features = feature_map.reshape(image_count, rows * columns, feature_size)
        logits, _ = self.class_predictor(
            image_features,
            self.class_embeddings.expand(image_count, -1, -1),
            torch.ones(
                image_count,
                len(self.class_embeddings),
                dtype=torch.bool,
                device=pixel_values.device,
            ),
        )
        return Owlv2ObjectDetectionOutput(
            # the postprocessor compares and scales in full precision
            logits=logits.float(),
            pred_boxes=self.box_predictor(image_features, feature_map).float(),
        )


# %% OpenVocabularyObjectDetection parameters


@dataclass(kw_only=True)
class OpenVocabularyObjectDetectionParameters(AnnotatorParameters):
    """Settings specific to this annotation operation."""

    classes: list[str] = field(default_factory=lambda: ["Cat", "Dog"])
    """Text labels to detect in the color image."""

    detection_model: str = "google/owlv2-base-patch16-ensemble"
    """Pretrained OWLv2 model name or local checkpoint directory."""

    detection_processor: str = "google/owlv2-base-patch16-ensemble"
    """Pretrained OWLv2 processor name or local checkpoint directory."""

    detection_threshold: float = 0.2
    """Confidence threshold for retaining detections."""

    segment_anything_model_path: str = "mobile_sam.pt"
    """Checkpoint for the Segment Anything model."""

    precision_mode: bool = False
    """Whether to predict object masks with Segment Anything."""

    refine_bounding_boxes: bool = False
    """Whether to refine boxes when ``precision_mode`` is enabled."""


# %% OpenVocabularyObjectDetection descriptor


@dataclass(kw_only=True)
class OpenVocabularyObjectDetectionDescriptor(
    AnnotatorDescriptor[OpenVocabularyObjectDetectionParameters]
):
    """Declarative configuration of :class:`OpenVocabularyObjectDetectionAnnotator`."""

    parameters: OpenVocabularyObjectDetectionParameters = field(
        default_factory=OpenVocabularyObjectDetectionParameters.from_defaults
    )
    """Effective settings initialized from application and annotator defaults."""


# %% OpenVocabularyObjectDetection annotator


@dataclass(kw_only=True, eq=False)
class OpenVocabularyObjectDetectionAnnotator(
    robokudo.annotators.core.ThreadedAnnotator[OpenVocabularyObjectDetectionDescriptor]
):
    """
    Detect configured text classes and optionally segment their image regions.
    """

    classes: list[str] = field(init=False)
    """
    Text labels supplied to the detection processor.
    """

    model: FixedClassOwlv2 = field(init=False, repr=False)
    """
    Loaded OWLv2 object detection model.
    """

    processor: Owlv2Processor = field(init=False, repr=False)
    """
    Processor for text and image inputs.
    """

    segment_anything_model: SegmentAnythingModel | None = field(
        init=False, default=None, repr=False
    )
    """
    Segmentation model when precision mode is enabled.
    """

    def __post_init__(self) -> None:
        """
        Load configured models after :meth:`robokudo.annotators.core.BaseAnnotator.__post_init__`.
        """
        super().__post_init__()
        self.classes = self.descriptor.parameters.classes
        self.model = FixedClassOwlv2.from_pretrained(
            self.descriptor.parameters.detection_model
        )
        self.model.to(self.device)
        self.processor = Owlv2Processor.from_pretrained(
            self.descriptor.parameters.detection_processor
        )
        self.model.set_classes(
            **self.tensors_on_device(
                tensors=self.processor(
                    text=self.classes, return_tensors="pt", padding=True
                )
            )
        )
        if self.descriptor.parameters.precision_mode:
            self.segment_anything_model = SegmentAnythingModel(
                self.descriptor.parameters.segment_anything_model_path
            )

    @property
    def device(self) -> torch.device:
        """
        The device the models run on, a GPU if there is one.
        """
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def tensors_on_device(
        self, *, tensors: Mapping[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """
        :param tensors: Named inputs of the detection model.
        :return: The same inputs on :attr:`device`.
        """
        return {name: tensor.to(self.device) for name, tensor in tensors.items()}

    def warm_up(self) -> None:
        """
        Detect objects, and the mask of one, in a blank image.
        """
        height, width = 480, 640
        blank_image = numpy.zeros((height, width, 3), dtype=numpy.uint8)
        self.detect_objects(image=blank_image)
        if self.descriptor.parameters.precision_mode:
            self.predict_masks(image=blank_image, boxes=[[0, 0, width, height]])

    @catch_and_raise_to_blackboard
    def compute(self) -> py_trees.common.Status:
        """
        Main method: Detect objects based on configured classes and update the visualization.

        :return: ``py_trees.common.Status.SUCCESS`` after processing the color image.
        """
        start_timer = default_timer()
        image = self.get_cas().get(view_name=CASViews.COLOR_IMAGE)
        object_hypotheses = self.detect_objects(image=image)
        visualization = self.visualize_objects(
            image=image, object_hypotheses=object_hypotheses
        )
        self.get_cas().annotations.extend(object_hypotheses)
        self.get_annotator_output_struct().set_image(img=visualization)
        self.feedback_message = f"Processing took {default_timer() - start_timer:.4f}s"
        return py_trees.common.Status.SUCCESS

    def detect_objects(
        self, *, image: numpy_typing.NDArray[numpy.uint8]
    ) -> list[ObjectHypothesis]:
        """
        Detect configured classes with optional masks cropped to their regions.

        :param image: Color image in BGR channel order.
        :return: Classified hypotheses with bounding boxes and optional masks.
        """
        inputs = self.processor(
            images=cv2.cvtColor(image, cv2.COLOR_BGR2RGB), return_tensors="pt"
        )
        with (
            torch.inference_mode(),
            torch.autocast(
                device_type=self.device.type,
                dtype=torch.float16,
                enabled=self.device.type == "cuda",
            ),
        ):
            outputs = self.model(**self.tensors_on_device(tensors=inputs))

        results = self.processor.post_process_grounded_object_detection(
            outputs=outputs,
            target_sizes=torch.Tensor([image.shape[:2]]),
            threshold=self.descriptor.parameters.detection_threshold,
        )
        result = results[0]
        object_hypotheses = []
        bounding_box_decimal_places = 2
        confidence_decimal_places = 3
        boxes = [
            [
                round(coordinate, bounding_box_decimal_places)
                for coordinate in detected_box.tolist()
            ]
            for detected_box in result[DetectionResultField.BOXES]
        ]
        masks = (
            self.predict_masks(image=image, boxes=boxes)
            if self.descriptor.parameters.precision_mode and boxes
            else [None] * len(boxes)
        )
        for box, mask, score, label in zip(
            boxes,
            masks,
            result[DetectionResultField.SCORES],
            result[DetectionResultField.LABELS],
        ):
            confidence = round(score.item(), confidence_decimal_places)
            logger.info(
                f"Detected {self.classes[label]} with confidence {confidence} at location {box}"
            )
            left, top, right, bottom = box
            object_hypothesis = ObjectHypothesis()
            object_hypothesis.roi.roi.pos.x = int(left)
            object_hypothesis.roi.roi.pos.y = int(top)
            object_hypothesis.roi.roi.width = int(right - left)
            object_hypothesis.roi.roi.height = int(bottom - top)
            if self.descriptor.parameters.precision_mode:
                object_hypothesis.roi.mask = mask
                if self.descriptor.parameters.refine_bounding_boxes:
                    self.refine_bounding_box(object_hypothesis=object_hypothesis)
                object_hypothesis.roi.mask = robokudo.utils.cv_helper.crop_image_roi(
                    object_hypothesis.roi.mask, object_hypothesis.roi
                )
            object_hypothesis.annotations.append(
                robokudo.types.annotation.Classification(
                    classname=self.classes[label],
                    source=self.get_class_name(),
                    confidence=confidence,
                )
            )
            object_hypotheses.append(object_hypothesis)
        return object_hypotheses

    def predict_mask(
        self, *, image: numpy_typing.NDArray[numpy.uint8], box: list[float]
    ) -> numpy_typing.NDArray[numpy.uint8]:
        """
        Predict a mask at the original color-image resolution.

        :param image: Color image in BGR channel order.
        :param box: Bounding box as ``[left, top, right, bottom]`` in image pixels.
        :return: Mask with foreground pixels set to 255 and background pixels to 0.
        """
        return self.predict_masks(image=image, boxes=[box])[0]

    def predict_masks(
        self, *, image: numpy_typing.NDArray[numpy.uint8], boxes: list[list[float]]
    ) -> numpy_typing.NDArray[numpy.uint8]:
        """
        Predict the mask of the object in each box at the original color-image
        resolution.

        :param image: Color image in BGR channel order.
        :param boxes: Bounding boxes as ``[left, top, right, bottom]`` in image pixels.
        :return: One mask per box, its foreground pixels set to 255 and its background
            pixels to 0.
        """
        half_precision_bits = 16
        result = self.segment_anything_model.predict(
            image,
            bboxes=boxes,
            labels=[SegmentPromptLabel.FOREGROUND] * len(boxes),
            quantize=half_precision_bits if self.device.type == "cuda" else None,
            verbose=False,
        )[0]
        masks = result.masks.data.cpu().numpy().astype(numpy.uint8)
        return masks * numpy.iinfo(numpy.uint8).max

    def refine_bounding_box(self, *, object_hypothesis: ObjectHypothesis) -> None:
        """
        Adjust a hypothesis's bounding box to the first contour of its mask.

        Empty masks leave the bounding box unchanged.

        :param object_hypothesis: Object Hypothesis with a full-image mask; updated in place.
        """
        contours, _ = cv2.findContours(
            object_hypothesis.roi.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            return
        logger.info(f"Attempting to fix {object_hypothesis.roi.roi}")
        left, top, width, height = cv2.boundingRect(contours[0])
        object_hypothesis.roi.roi.pos.x = int(left)
        object_hypothesis.roi.roi.pos.y = int(top)
        object_hypothesis.roi.roi.width = int(width)
        object_hypothesis.roi.roi.height = int(height)
        logger.info(f"After fix: {object_hypothesis.roi.roi}")

    def visualize_objects(
        self,
        *,
        image: numpy_typing.NDArray[numpy.uint8],
        object_hypotheses: list[ObjectHypothesis],
    ) -> numpy_typing.NDArray[numpy.uint8]:
        """
        Draw detection labels, bounding boxes, and optional colored masks.

        :param image: Color image in BGR channel order.
        :param object_hypotheses: Hypotheses with optional masks cropped to their
            regions.
        :return: Annotated copy of the color image.
        """
        visualization = image.copy()
        robokudo.utils.annotator_helper.draw_bounding_boxes_from_object_hypotheses(
            visualization, object_hypotheses, get_box_text
        )
        if not self.descriptor.parameters.precision_mode:
            return visualization
        palette = (
            NamedColor.BLUE.color,
            NamedColor.GREEN.color,
            NamedColor.RED.color,
            NamedColor.MAGENTA.color,
            NamedColor.CYAN.color,
        )
        # Convert normalized RGB colors to OpenCV's byte-valued BGR.
        mask_colors = numpy.rint(
            numpy.array([color.to_red_green_blue()[::-1] for color in palette])
            * numpy.iinfo(numpy.uint8).max
        ).astype(numpy.uint8)
        for index, object_hypothesis in enumerate(object_hypotheses):
            image_region = robokudo.utils.cv_helper.crop_image_roi(
                visualization, object_hypothesis.roi
            )
            image_region[object_hypothesis.roi.mask == numpy.iinfo(numpy.uint8).max] = (
                mask_colors[index % len(mask_colors)]
            )
        return visualization
