"""
Building a joint probability tree where the ``jpt`` extra may be missing.
"""

from __future__ import annotations

# %% imports
import importlib.util
from enum import StrEnum

from typing_extensions import TYPE_CHECKING, Any

from krrood.probabilistic_models.learning.structure.jpt.exceptions import (
    JointProbabilityTreeNotInstalledError,
)

if TYPE_CHECKING:
    from krrood.probabilistic_models.learning.structure.jpt.jpt import (
        JointProbabilityTree,
    )


# %% optional modules


class OptionalModule(StrEnum):
    """
    Modules an extra of krrood-probabilistic-models installs, named as they are imported.
    """

    JPT = "jpt"
    """
    The module of the pyjpt library, which the ``jpt`` extra installs.
    """


# %% construction


def build_joint_probability_tree(**parameters: Any) -> JointProbabilityTree:
    """
    :param parameters: The fields of the tree.
    :return: A new joint probability tree.
    :raises JointProbabilityTreeNotInstalledError: If the ``jpt`` extra is not installed.
    """
    if importlib.util.find_spec(OptionalModule.JPT) is None:
        raise JointProbabilityTreeNotInstalledError()
    from krrood.probabilistic_models.learning.structure.jpt.jpt import (
        JointProbabilityTree,
    )

    return JointProbabilityTree(**parameters)
