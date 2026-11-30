"""
Annotators checking a condition on the common analysis structure, which succeed if it
holds, fail otherwise and never return RUNNING.

.. note:: For RUNNING status checks, use ``CommonAnalysisStructureCondition`` instead.
"""

import functools

from py_trees.common import Status
from typing_extensions import Callable

from robokudo.annotators.core import BaseAnnotator
from robokudo.common_analysis_structure import CommonAnalysisStructure
from robokudo.exceptions import (
    CommonAnalysisStructureCheckConfigurationError,
    CommonAnalysisStructureCheckFailed,
)
from robokudo.types.scene import ObjectHypothesis


class CommonAnalysisStructureCheckFunc(BaseAnnotator):
    """
    Succeeds if its function returns True for the common analysis structure and fails if
    it returns False.

    .. warning:: Raises an exception if initialized without a function.
    """

    def __init__(
        self,
        name: str = "CommonAnalysisStructureCheckFunc",
        func: Callable[[CommonAnalysisStructure], bool] | None = None,
        raise_with_str: str = "",
    ) -> None:
        """
        Initialize the common analysis structure condition checker.

        :param name: Name of this node in the behavior tree
        :param func: Function that evaluates common analysis structure conditions, must
            return bool
        :param raise_with_str: Error message to raise on failure, empty string disables
            raising
        :raises CommonAnalysisStructureCheckConfigurationError: If func is None
        """
        super(CommonAnalysisStructureCheckFunc, self).__init__(name=name)
        if func is None:
            raise CommonAnalysisStructureCheckConfigurationError(component_name=name)
        self.func = func
        self.raise_with_str = raise_with_str

    def update(self) -> Status:
        """
        Check the common analysis structure condition.

        :return: SUCCESS if condition is True, FAILURE if False
        :raises CommonAnalysisStructureCheckFailed: If raise_with_str is set and
            condition is False
        """
        common_analysis_structure = self.get_common_analysis_structure()
        if self.func(common_analysis_structure):
            return Status.SUCCESS
        else:
            if self.raise_with_str != "":
                raise CommonAnalysisStructureCheckFailed(reason=self.raise_with_str)
            else:
                return Status.FAILURE


def any_of_type_present(
    annotation_type: type, common_analysis_structure: CommonAnalysisStructure
) -> bool:
    """
    Check if any annotations of a specific type exist in the common analysis structure.

    :param annotation_type: Type of annotation to check for
    :param common_analysis_structure: Common Analysis System instance
    :return: True if at least one annotation exists, False otherwise
    """
    annotations = common_analysis_structure.filter_annotations_by_type(
        type_to_include=annotation_type
    )
    return len(annotations) > 0


class CommonAnalysisStructureCheckAnnotationTypeExists(
    CommonAnalysisStructureCheckFunc
):
    """
    Succeeds if the common analysis structure holds at least one annotation of the given
    type, and fails otherwise.
    """

    def __init__(
        self,
        name: str = "CommonAnalysisStructureCheckAnnotationTypeExists",
        annotation_type: type | None = None,
        raise_with_str: str = "",
    ) -> None:
        """
        Initialize annotation type checker.

        :param name: Name of this node in the behavior tree
        :param annotation_type: Type of annotation to check for
        :param raise_with_str: Error message to raise on failure, empty string disables
            raising. This is useful in scenarios where you want to raise an error which
            will be sent via the Query Interface to the caller.
        """
        func = functools.partial(any_of_type_present, annotation_type)
        super(CommonAnalysisStructureCheckAnnotationTypeExists, self).__init__(
            name=name, func=func, raise_with_str=raise_with_str
        )


class CommonAnalysisStructureCheckOHExists(
    CommonAnalysisStructureCheckAnnotationTypeExists
):
    """
    Succeeds if the common analysis structure holds at least one ObjectHypothesis
    annotation, and fails otherwise.
    """

    def __init__(
        self,
        name: str = "CommonAnalysisStructureCheckOHExists",
        raise_with_str: str = "",
    ) -> None:
        """
        Initialize ObjectHypothesis checker.

        :param name: Name of this node in the behavior tree
        :param raise_with_str: Error message to raise on failure, empty string disables
            raising
        """
        super(CommonAnalysisStructureCheckOHExists, self).__init__(
            name=name, annotation_type=ObjectHypothesis, raise_with_str=raise_with_str
        )
