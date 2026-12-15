import collections.abc
import pytest
from krrood.ormatic.exceptions import UnsupportedColumnType
from krrood.ormatic.utils import get_python_type_from_sqlalchemy_column
from krrood.inheritance_path_length import inheritance_path_length

from ..dataset.example_classes import *


class A: ...


class B(A): ...


class C(A): ...


class D(B, C): ...


class E(D, B): ...


class WackyEnum(E, Enum): ...


def test_distance_between_classes():
    assert (
        inheritance_path_length(
            child_class=KRROODPosition5D, parent_class=KRROODPosition
        )
        == 2
    )
    assert (
        inheritance_path_length(
            child_class=KRROODPosition, parent_class=KRROODPosition5D
        )
        is None
    )
    assert inheritance_path_length(child_class=Atom, parent_class=Symbol) == 1
    assert (
        inheritance_path_length(
            child_class=MultipleInheritance, parent_class=PrimaryBase
        )
        == 1
    )
    assert inheritance_path_length(child_class=D, parent_class=A) == 2
    assert inheritance_path_length(child_class=E, parent_class=A) == 2
    assert inheritance_path_length(child_class=WackyEnum, parent_class=Enum) == 1


def test_sqlalchemy_column_type_extraction():
    from krrood.ormatic.custom_types import PolymorphicEnumType
    from sqlalchemy import Boolean, Column, Integer, String

    assert get_python_type_from_sqlalchemy_column(Column(Integer)) == int
    assert get_python_type_from_sqlalchemy_column(Column(String)) == str
    assert get_python_type_from_sqlalchemy_column(Column(Boolean)) == bool
    assert get_python_type_from_sqlalchemy_column(Column(PolymorphicEnumType)) == Enum

    class TestUnsupportedCustomType(TypeDecorator):
        impl = types.Unicode(50)
        cache_ok = True

        def process_bind_param(self, value, dialect):
            return value

        def process_result_value(self, value, dialect):
            return value

    with pytest.raises(UnsupportedColumnType):
        get_python_type_from_sqlalchemy_column(Column(TestUnsupportedCustomType))


def test_krrood_custom_types_report_their_python_type():
    import enum
    import pathlib

    import numpy as np

    from krrood.adapters.json_serializer import JSONData
    from krrood.ormatic.custom_types import (
        JSONDataType,
        NumpyType,
        PathType,
        PolymorphicEnumType,
        TypeType,
    )

    assert TypeType().python_type is type
    assert PolymorphicEnumType().python_type is enum.Enum
    assert JSONDataType().python_type is JSONData
    assert PathType().python_type is pathlib.Path
    assert NumpyType().python_type is np.ndarray


def test_a_column_storing_classes_holds_type():
    from sqlalchemy import Column

    from krrood.ormatic.custom_types import TypeType

    assert get_python_type_from_sqlalchemy_column(Column(TypeType)) is type


def test_column_type_reporting_object_as_python_type_is_unsupported():
    from sqlalchemy import Column

    class ColumnTypeWithoutSpecificPythonType(TypeDecorator):
        impl = types.Unicode(50)
        cache_ok = True

        @property
        def python_type(self) -> type:
            return object

    with pytest.raises(UnsupportedColumnType):
        get_python_type_from_sqlalchemy_column(
            Column(ColumnTypeWithoutSpecificPythonType)
        )


# %% virtual subclasses


def test_a_virtual_subclass_is_one_level_below_its_abstract_base_class():
    """
    A class an abstract base class claims through registration or a subclass hook, such
    as :class:`list` for :class:`collections.abc.Sequence`, reaches it through none of
    its bases and is one level below it.
    """
    assert (
        inheritance_path_length(child_class=list, parent_class=collections.abc.Sequence)
        == 1
    )
