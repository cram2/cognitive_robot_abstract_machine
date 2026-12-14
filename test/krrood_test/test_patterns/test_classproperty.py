"""
Tests of properties read on the class.
"""

from __future__ import annotations

import pytest

from ..dataset.abstract_classproperties import (
    AbstractDescription,
    ImplementedDescription,
    InheritedAbstractDescription,
)

# %% abstract classproperties


def test_a_classproperty_wrapping_an_abstract_method_is_abstract() -> None:
    """
    An abstract base class records an abstract classproperty, as it does a property.
    """
    assert AbstractDescription.__abstractmethods__ == frozenset({"describe"})


def test_a_class_implementing_an_abstract_classproperty_is_not_abstract() -> None:
    """
    Implementing the classproperty removes it from the abstract methods.
    """
    assert ImplementedDescription.__abstractmethods__ == frozenset()


def test_a_subclass_inheriting_an_abstract_classproperty_stays_abstract() -> None:
    """
    A subclass that gives the classproperty no value cannot be instantiated.
    """
    assert InheritedAbstractDescription.__abstractmethods__ == frozenset({"describe"})
    with pytest.raises(TypeError):
        InheritedAbstractDescription()


def test_an_abstract_classproperty_read_on_its_class_carries_its_docstring() -> None:
    """
    Reading an abstract classproperty on its class documents it as its accessor does.
    """
    assert (
        AbstractDescription.describe.__doc__
        == vars(AbstractDescription)["describe"].fget.__doc__
    )
