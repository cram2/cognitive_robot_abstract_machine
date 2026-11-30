"""
Tests of building joint probability trees, the default learning method, where the
``jpt`` extra may be missing.
"""

from __future__ import annotations

import importlib.util
from importlib.machinery import ModuleSpec

import pytest
from typing_extensions import Any

from krrood.probabilistic_models.learning.structure.jpt.construction import (
    OptionalModule,
    build_joint_probability_tree,
)
from krrood.probabilistic_models.learning.structure.jpt.exceptions import (
    JointProbabilityTreeNotInstalledError,
)
from krrood.probabilistic_models.learning.structure.jpt.jpt import JointProbabilityTree
from krrood.probabilistic_models.probabilistic_circuit.relational.part_learning_methods import (
    PartLearningMethods,
)


# %% fixtures


@pytest.fixture
def jpt_extra_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Make the module of the ``jpt`` extra look uninstalled.
    """
    find_spec = importlib.util.find_spec

    def find_spec_without_jpt(name: str, *arguments: Any) -> ModuleSpec | None:
        if name == OptionalModule.JPT:
            return None
        return find_spec(name, *arguments)

    monkeypatch.setattr(importlib.util, "find_spec", find_spec_without_jpt)


# %% building with the extra installed


def test_the_default_part_learning_method_is_a_joint_probability_tree() -> None:
    assert isinstance(PartLearningMethods().default, JointProbabilityTree)


def test_building_passes_the_fields_to_the_tree() -> None:
    tree = build_joint_probability_tree(minimum_samples_per_leaf=20)

    assert tree.minimum_samples_per_leaf == 20


# %% building without the extra


@pytest.mark.usefixtures("jpt_extra_missing")
def test_building_without_the_jpt_extra_raises() -> None:
    with pytest.raises(JointProbabilityTreeNotInstalledError):
        build_joint_probability_tree()


@pytest.mark.usefixtures("jpt_extra_missing")
def test_the_default_learning_method_without_the_jpt_extra_raises() -> None:
    with pytest.raises(JointProbabilityTreeNotInstalledError):
        PartLearningMethods()


@pytest.mark.usefixtures("jpt_extra_missing")
def test_a_given_learning_method_needs_no_jpt_extra() -> None:
    assert PartLearningMethods(default=None).default is None
