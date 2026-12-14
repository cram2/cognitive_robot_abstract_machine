"""
Choosing the detectors a run uses from what it is asked to detect.

Every kind of detector has to be defined before the kinds are searched, which is what
the imports of the detector modules below are for.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass

from krrood.utils import recursive_subclasses
from typing_extensions import Self

from segmind.detectors import (  # noqa: F401
    agent_event_detector_nodes,
    atomic_event_detectors_nodes,
    coarse_event_detector_nodes,
    mechanism_detector_nodes,
    spatial_relation_detector_nodes,
)
from segmind.detectors.base import AbstractDetector


@dataclass(frozen=True, kw_only=True)
class DetectorSelection:
    """
    The kinds of detector a run uses: those asked for and every kind they are read from.

    Asking for what is to be detected is enough. A pick-up is read from supports and
    translations, so asking for pick-ups brings their detectors along; a detector that
    can use grasps as well, but does not need them, does not bring grasps along.
    """

    detector_types: tuple[type[AbstractDetector], ...]
    """
    Every kind chosen, each after the kinds it is read from.
    """

    @classmethod
    def from_all_detector_types(cls) -> Self:
        """
        :return: Every concrete kind of detector SegMind defines, each after the kinds
            it is read from.
        """
        segmind_modules = {
            agent_event_detector_nodes.__name__,
            atomic_event_detectors_nodes.__name__,
            coarse_event_detector_nodes.__name__,
            mechanism_detector_nodes.__name__,
            spatial_relation_detector_nodes.__name__,
        }
        return cls.from_detector_types(
            *(
                candidate
                for candidate in recursive_subclasses(AbstractDetector)
                if not inspect.isabstract(candidate)
                and candidate.__module__ in segmind_modules
            )
        )

    @classmethod
    def from_detector_types(cls, *asked_for: type[AbstractDetector]) -> Self:
        """
        :param asked_for: The kinds of detector a run is asked to use.
        :return: Those kinds and everything they need.
        """
        chosen: list[type[AbstractDetector]] = []
        for detector_type in asked_for:
            cls._choose(detector_type=detector_type, chosen=chosen)
        return cls(detector_types=tuple(chosen))

    @classmethod
    def _choose(
        cls,
        *,
        detector_type: type[AbstractDetector],
        chosen: list[type[AbstractDetector]],
    ) -> None:
        """
        Add ``detector_type`` to ``chosen`` after what it is read from.
        """
        if detector_type in chosen:
            return
        for required in detector_type.get_required_detector_types():
            cls._choose(detector_type=required, chosen=chosen)
        chosen.append(detector_type)
