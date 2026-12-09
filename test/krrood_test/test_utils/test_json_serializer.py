import datetime
import json
import pathlib
import re
import tracemalloc
import uuid
from dataclasses import dataclass, field
from datetime import timedelta
from enum import Enum
from typing_extensions import Any, Self

import numpy as np
import pytest
from sortedcontainers import SortedSet

from krrood.adapters.exceptions import (
    MissingTypeError,
    InvalidTypeFormatError,
    UnknownModuleError,
    ClassNotFoundError,
    ObjectArraySerializationError,
    StructuredArraySerializationError,
)
from krrood.adapters.json_field import JSONField
from krrood.adapters.json_serializer import (
    SubclassJSONSerializer,
    to_json,
    from_json,
    JSONAttributeDiff,
    shallow_diff_json,
    DataclassJSONSerializer,
    JSONSerializableTypeRegistry,
    WrappedFieldJSONSerializer,
)
from krrood.class_diagrams.class_diagram import WrappedClass
from krrood.class_diagrams.leaf_kind import LeafKind
from krrood.class_diagrams.wrapped_field import WrappedField
from krrood.utils import get_full_class_name


@dataclass(kw_only=True)
class Animal(SubclassJSONSerializer):
    """
    Base animal used in tests.
    """

    name: str
    age: int
    owners: list[str] = field(default_factory=list)

    def to_json(self):
        data = super().to_json()
        data.update(
            {
                "name": self.name,
                "age": self.age,
                "owners": self.owners,
            }
        )
        return data

    @classmethod
    def _from_json(cls, *, data, **kwargs):
        return cls(
            name=(data["name"]),
            age=(data["age"]),
            owners=(data["owners"]),
        )


@dataclass(kw_only=True)
class Dog(Animal):
    """
    Dog subtype for tests.
    """

    breed: str = "mixed"

    def to_json(self):
        data = super().to_json()
        data.update(
            {
                "breed": self.breed,
            }
        )
        return data

    @classmethod
    def _from_json(cls, *, data, **kwargs):
        return cls(
            name=(data["name"]),
            age=(data["age"]),
            breed=(data["breed"]),
            owners=(data["owners"]),
        )


@dataclass(kw_only=True)
class Bulldog(Dog):
    """
    Deep subtype to ensure deep discovery works.
    """

    stubborn: bool = True

    def to_json(self):
        data = super().to_json()
        data.update(
            {
                "stubborn": (self.stubborn),
            }
        )
        return data

    @classmethod
    def _from_json(cls, *, data, **kwargs):
        return cls(
            name=(data["name"]),
            age=(data["age"]),
            breed=(data["breed"]),
            stubborn=(data["stubborn"]),
        )


@dataclass(kw_only=True)
class Cat(Animal):
    """
    Cat subtype for tests.
    """

    lives: int = 9

    def to_json(self):
        data = super().to_json()
        data.update(
            {
                "lives": (self.lives),
            }
        )
        return data

    @classmethod
    def _from_json(cls, *, data, **kwargs):
        return cls(
            name=(data["name"]),
            age=(data["age"]),
            lives=(data["lives"]),
        )


@dataclass(kw_only=True)
class ClassThatNeedsKWARGS(SubclassJSONSerializer):
    a: int
    b: float = 0

    def to_json(self) -> dict[str, Any]:
        return {**super().to_json(), "a": (self.a)}

    @classmethod
    def _from_json(cls, *, data: dict[str, Any], **kwargs) -> Self:
        return cls(a=(data["a"]), b=(kwargs["b"]))


@dataclass(kw_only=True)
class ClassThatNeedsKWARGSInList(SubclassJSONSerializer):
    a: int
    b: list[ClassThatNeedsKWARGS] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        return {**super().to_json(), "a": (self.a), "b": to_json(self.b)}

    @classmethod
    def _from_json(cls, *, data: dict[str, Any], **kwargs) -> Self:
        return cls(a=(data["a"]), b=from_json(data["b"], **kwargs))


@dataclass(kw_only=True)
class ClassWithDict(DataclassJSONSerializer):
    a: dict[str, int]


@dataclass(kw_only=True)
class ClassWithList(DataclassJSONSerializer):
    a: list


@dataclass(kw_only=True)
class ClassWithSet(DataclassJSONSerializer):
    a: set


@dataclass(kw_only=True)
class ClassWithTuple(DataclassJSONSerializer):
    a: tuple


@dataclass(kw_only=True)
class ClassWithSortedSet(DataclassJSONSerializer):
    a: SortedSet


@dataclass(kw_only=True)
class ClassWithFrozenSet(DataclassJSONSerializer):
    a: frozenset


class CustomEnum(str, Enum):
    A = "a"
    B = "b"


def test_roundtrip_dog_and_cat():
    dog = Dog(name="Rex", age=5, breed="Shepherd")
    cat = Cat(name="Misty", age=3, lives=7)

    dog_json = dog.to_json()
    cat_json = cat.to_json()

    assert dog_json[JSONField.TYPE] == get_full_class_name(Dog)
    assert cat_json[JSONField.TYPE] == get_full_class_name(Cat)

    dog2 = SubclassJSONSerializer.from_json(data=dog_json)
    cat2 = SubclassJSONSerializer.from_json(data=cat_json)

    assert isinstance(dog2, Dog)
    assert isinstance(cat2, Cat)
    assert dog2 == dog
    assert cat2 == cat


def test_deep_subclass_discovery():
    b = Bulldog(name="Butch", age=4, breed="Bulldog", stubborn=True)
    b_json = b.to_json()

    assert b_json[JSONField.TYPE] == get_full_class_name(Bulldog)

    b2 = SubclassJSONSerializer.from_json(data=b_json)
    assert isinstance(b2, Bulldog)
    assert b2 == b


def test_unknown_module_raises_unknown_module_error():
    with pytest.raises(UnknownModuleError):
        SubclassJSONSerializer.from_json(data={JSONField.TYPE: "non.existent.Class"})


def test_missing_type_raises_missing_type_error():
    with pytest.raises(MissingTypeError):
        SubclassJSONSerializer.from_json(data={})


def test_invalid_type_format_raises_invalid_type_format_error():
    with pytest.raises(InvalidTypeFormatError):
        SubclassJSONSerializer.from_json(data={JSONField.TYPE: "NotAQualifiedName"})


essential_existing_module = "krrood.utils"


def test_class_not_found_raises_class_not_found_error():
    with pytest.raises(ClassNotFoundError):
        SubclassJSONSerializer.from_json(
            data={JSONField.TYPE: f"{essential_existing_module}.DoesNotExist"}
        )


def test_uuid_encoding():
    u = uuid.uuid4()
    encoded = to_json(u)
    result = from_json(encoded)
    assert u == result

    us = [uuid.uuid4(), uuid.uuid4()]
    encoded = to_json(us)
    result = from_json(encoded)
    assert us == result


def test_with_kwargs():
    obj = ClassThatNeedsKWARGS(a=1, b=2.0)
    data = obj.to_json()
    result = from_json(data, b=2.0)
    assert obj == result


def test_with_kwargs_in_list():
    obj = ClassThatNeedsKWARGSInList(a=1, b=[ClassThatNeedsKWARGS(a=1, b=2.0)])
    data = obj.to_json()
    result = from_json(data, b=2.0)
    assert obj == result


def test_list_of_enums():
    obj = [CustomEnum.A, CustomEnum.B]
    data = to_json(obj)
    result = from_json(data)
    assert result == obj


def test_string_enum_member_comes_back_as_the_member():
    """
    Regression test: a member of an enum that is also a ``str`` used to be written as
    its bare string, since it passed as a leaf value, and so came back as a plain
    ``str`` that merely compared equal to the member.
    """
    data = json.loads(json.dumps(to_json(CustomEnum.A)))
    result = from_json(data)
    assert type(result) is CustomEnum
    assert result is CustomEnum.A


def test_exception():
    e = ImportError("test")
    data = to_json(e)
    result = from_json(data)

    assert isinstance(result, ImportError)
    assert result.args == e.args


def test_classes():
    obj = [Dog(name="muh", age=23, owners="cow"), Dog]
    data = to_json(obj)
    result = from_json(data)
    assert result == obj


def test_json_attribute_diff_roundtrip():
    diff = JSONAttributeDiff(
        attribute_name="test", added_values=[1, 2], removed_values=[3]
    )
    data = diff.to_json()
    result = from_json(data)
    assert isinstance(result, JSONAttributeDiff)
    assert diff == result


def test_json_attribute_diff_empty():
    diff = JSONAttributeDiff(attribute_name="test")
    assert diff.added_values == []
    assert diff.removed_values == []
    data = diff.to_json()
    result = from_json(data)
    assert diff == result


def test_shallow_diff_json():
    orig = {"a": 1, "b": [1, 2], "c": "foo"}
    new = {"a": 2, "b": [2, 3], "c": "bar"}
    diffs = shallow_diff_json(orig, new)

    diff_dict = {d.attribute_name: d for d in diffs}

    assert "a" in diff_dict
    assert diff_dict["a"].added_values == [2]

    assert "b" in diff_dict
    assert set(diff_dict["b"].added_values) == {3}
    assert set(diff_dict["b"].removed_values) == {1}

    assert "c" in diff_dict
    assert diff_dict["c"].added_values == ["bar"]


def test_update_from_json_diff():
    dog = Dog(
        name="Rex",
        age=5,
        breed="Shepherd",
        owners=["Alice", "Bob"],
    )
    orig_json = dog.to_json()
    new_json = orig_json.copy()
    new_json["name"] = "Max"
    new_json["age"] = 6
    new_json["owners"] = ["Alice", "Charlie"]

    diffs = shallow_diff_json(orig_json, new_json)

    dog.update_from_json_diff(diffs=diffs)

    assert dog.name == "Max"
    assert dog.age == 6
    assert dog.owners == ["Alice", "Charlie"]


def test_shallow_diff_json_nested():
    dog1 = Dog(name="Rex", age=5)
    dog2 = Dog(name="Max", age=6)

    orig = {"pet": dog1.to_json()}
    new = {"pet": dog2.to_json()}

    diffs = shallow_diff_json(orig, new)
    assert len(diffs) == 1
    assert diffs[0].attribute_name == "pet"
    added_values = from_json(diffs[0].added_values)
    assert isinstance(added_values[0], Dog)
    assert added_values[0].name == "Max"


def test_nparray():
    obj = np.array([1, 2, 3])
    data = to_json(obj)
    result = from_json(data)
    assert np.allclose(result, obj)

    obj = np.array([1, 2, 3], dtype=np.float64)
    data = to_json(obj)
    result = from_json(data)
    assert np.allclose(result, obj)

    obj = np.array([1.3, 2, 3], dtype=np.float64)
    data = to_json(obj)
    result = from_json(data)
    assert np.allclose(result, obj)


def test_an_array_keeps_its_shape_and_element_type_exactly():
    obj = np.arange(12, dtype=np.float32).reshape(3, 4) / 7

    result = from_json(to_json(obj))

    assert result.dtype == obj.dtype
    np.testing.assert_array_equal(result, obj)


def test_an_array_without_dimensions_keeps_its_shape():
    obj = np.array(2.5)

    result = from_json(to_json(obj))

    assert result.shape == obj.shape
    assert result == obj


def test_serializing_an_array_holds_less_than_twice_its_bytes():
    """
    Large arrays, such as the vertices of a mesh, are serialized whenever they are
    synchronized, so their json must not take many times their own memory.
    """
    obj = np.linspace(0.0, 1.0, 100_000)

    tracemalloc.start()
    data = to_json(obj)
    held, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert held < 2 * obj.nbytes


def test_an_array_of_python_objects_is_not_serialized():
    with pytest.raises(ObjectArraySerializationError):
        to_json(np.array([object(), object()]))


def test_an_array_of_records_is_not_serialized():
    with pytest.raises(StructuredArraySerializationError):
        to_json(np.zeros(2, dtype=[("x", np.float64), ("count", np.int32)]))


@dataclass(kw_only=True)
class Foo:
    bar: str = "baz"
    muh: int = field(default_factory=lambda: 42)


def test_dataclass_with_default_factory():
    foo = Foo()
    data = to_json(foo)
    result = from_json(data)
    assert result == foo


def test_dataclass_dict():
    cls = ClassWithDict(a={"foo": 1})
    data = to_json(cls)
    result = from_json(data)
    assert result == cls


def test_dataclass_list():
    cls = ClassWithList(a=[3, 1, 2])
    data = to_json(cls)
    assert data["a"] == {
        JSONField.COLLECTION_TYPE: get_full_class_name(list),
        JSONField.ITEMS: [3, 1, 2],
    }
    result = from_json(data)
    assert result == cls
    assert isinstance(result.a, list)


def test_dataclass_set():
    cls = ClassWithSet(a={1, 2, 3})
    data = to_json(cls)
    assert data["a"][JSONField.COLLECTION_TYPE] == get_full_class_name(set)
    assert sorted(data["a"][JSONField.ITEMS]) == [1, 2, 3]
    result = from_json(data)
    assert result == cls
    assert isinstance(result.a, set)


def test_dataclass_tuple():
    cls = ClassWithTuple(a=(3, 1, 2))
    data = to_json(cls)
    assert data["a"] == {
        JSONField.COLLECTION_TYPE: get_full_class_name(tuple),
        JSONField.ITEMS: [3, 1, 2],
    }
    result = from_json(data)
    assert result == cls
    assert isinstance(result.a, tuple)


def test_dataclass_sorted_set():
    cls = ClassWithSortedSet(a=SortedSet([3, 1, 2]))
    data = to_json(cls)
    assert data["a"] == {
        JSONField.COLLECTION_TYPE: get_full_class_name(SortedSet),
        JSONField.ITEMS: [1, 2, 3],
    }
    result = from_json(data)
    assert result == cls
    assert isinstance(result.a, SortedSet)


def test_dataclass_frozen_set():
    cls = ClassWithFrozenSet(a=frozenset({1, 2, 3}))
    data = to_json(cls)
    assert data["a"][JSONField.COLLECTION_TYPE] == get_full_class_name(frozenset)
    assert sorted(data["a"][JSONField.ITEMS]) == [1, 2, 3]
    result = from_json(data)
    assert result == cls
    assert isinstance(result.a, frozenset)


# %% leaf kinds


@pytest.mark.parametrize("leaf_class", LeafKind.JSON_SCALAR.value)
def test_json_scalar_serializes_as_itself(leaf_class):
    value = leaf_class()
    assert to_json(value) is value
    assert from_json(value) is value


@pytest.mark.parametrize(
    "value",
    [1, 1.5, "text", CustomEnum.A, datetime.datetime(2026, 1, 1), True, ...],
)
def test_orm_scalar_covers_single_column_values(value):
    assert isinstance(value, LeafKind.ORM_SCALAR.value)


# %% durations


def test_timedelta_roundtrip():
    duration = timedelta(seconds=5)
    result = from_json(to_json(duration))
    assert result == duration


def test_timedelta_keeps_sub_second_resolution():
    duration = timedelta(days=2, seconds=3, microseconds=4)
    result = from_json(to_json(duration))
    assert result == duration


@dataclass(kw_only=True)
class HasDuration:
    """
    A dataclass carrying a duration, as the statechart nodes that are sent as JSON do.
    """

    timeout: timedelta = field(default_factory=lambda: timedelta(seconds=5))


def test_timedelta_field_of_a_dataclass_roundtrips():
    obj = HasDuration()
    result = from_json(to_json(obj))
    assert result == obj


# %% standard library values


STANDARD_LIBRARY_VALUES = [
    datetime.datetime(2026, 11, 29, 8, 30, 15, 123456),
    datetime.datetime(2026, 11, 29, 8, 30, tzinfo=datetime.timezone.utc),
    datetime.datetime(
        2026, 11, 29, 8, 30, tzinfo=datetime.timezone(datetime.timedelta(hours=-3))
    ),
    datetime.timezone(datetime.timedelta(hours=2)),
    datetime.timezone(datetime.timedelta(hours=-3), "BRT"),
    pathlib.PurePosixPath("/a/b"),
    pathlib.PureWindowsPath("C:/a/b"),
    range(1, 10, 2),
    slice(1, None, -1),
    re.compile("a+b", re.IGNORECASE),
]


@pytest.mark.parametrize(
    "value",
    STANDARD_LIBRARY_VALUES,
    ids=[repr(value) for value in STANDARD_LIBRARY_VALUES],
)
def test_standard_library_value_roundtrips(value):
    result = from_json(json.loads(json.dumps(to_json(value))))

    assert result == value
    assert type(result) is type(value)


def test_timezone_keeps_its_name():
    zone = datetime.timezone(datetime.timedelta(hours=-3), "BRT")

    result = from_json(to_json(zone))

    assert result.tzname(None) == zone.tzname(None)


def test_datetime_keeps_its_offset_from_utc():
    moment = datetime.datetime(
        2026, 11, 29, 8, 30, tzinfo=datetime.timezone(datetime.timedelta(hours=2))
    )

    result = from_json(to_json(moment))

    assert result.utcoffset() == moment.utcoffset()


@dataclass(kw_only=True)
class HasMoment:
    """
    A dataclass carrying a point in time, as recorded events do.
    """

    occurred_at: datetime.datetime


def test_datetime_field_of_a_dataclass_roundtrips():
    instance = HasMoment(
        occurred_at=datetime.datetime(2026, 11, 29, tzinfo=datetime.timezone.utc)
    )

    assert from_json(to_json(instance)) == instance


# %% dictionaries


class DictionaryKeyColour(Enum):
    """
    A key a dictionary cannot hold as a JSON object key.
    """

    RED = 1
    """
    A colour.
    """


DICTIONARIES = [
    {"b": 1, "a": 2},
    {2: [1.0, 2.0], 1: []},
    {DictionaryKeyColour.RED: {"inner": True}},
    {},
]


@pytest.mark.parametrize(
    "dictionary", DICTIONARIES, ids=[repr(value) for value in DICTIONARIES]
)
def test_dictionary_roundtrips_with_its_keys_and_their_order(dictionary):
    result = from_json(json.loads(json.dumps(to_json(dictionary))))

    assert result == dictionary
    assert list(result) == list(dictionary)
    assert [type(key) for key in result] == [type(key) for key in dictionary]


def test_list_of_dictionaries_roundtrips():
    value = [{"a": 1}, {"b": 2}]

    assert from_json(json.loads(json.dumps(to_json(value)))) == value


# %% serializers registered for a type


@pytest.mark.parametrize(
    "clazz",
    [datetime.timezone, pathlib.PurePath, pathlib.PurePosixPath, range, re.Pattern],
)
def test_type_with_its_own_serializer_is_recognised(clazz):
    assert JSONSerializableTypeRegistry().has_type_specific_serializer(clazz=clazz)


@dataclass(kw_only=True)
class DataclassWithoutOwnSerializer:
    """
    A dataclass that only the generic dataclass serializer can handle.
    """

    value: int
    """
    Some value.
    """


@pytest.mark.parametrize("clazz", [DataclassWithoutOwnSerializer, object])
def test_type_without_its_own_serializer_is_not_recognised(clazz):
    assert not JSONSerializableTypeRegistry().has_type_specific_serializer(clazz=clazz)


# %% list diffs with repeated items


class TestListDiffWithRepeatedItems:
    """
    A list diff counts how often an item occurs, so applying it reproduces lists that
    hold an item more than once.
    """

    def test_diff_records_an_item_added_again(self):
        diffs = shallow_diff_json({"owners": ["Alice"]}, {"owners": ["Alice", "Alice"]})

        assert diffs == [
            JSONAttributeDiff(attribute_name="owners", added_values=["Alice"])
        ]

    def test_update_appends_an_item_added_again(self):
        dog = Dog(name="Rex", age=5, owners=["Alice", "Bob"])
        original_json = dog.to_json()
        new_json = {**original_json, "owners": ["Alice", "Bob", "Alice"]}

        dog.update_from_json_diff(diffs=shallow_diff_json(original_json, new_json))

        assert dog.owners == new_json["owners"]

    def test_update_removes_the_last_occurrence_of_a_removed_item(self):
        dog = Dog(name="Rex", age=5, owners=["Alice", "Bob", "Alice"])
        original_json = dog.to_json()
        new_json = {**original_json, "owners": ["Alice", "Bob"]}

        dog.update_from_json_diff(diffs=shallow_diff_json(original_json, new_json))

        assert dog.owners == new_json["owners"]


# %% fields of classes


def test_a_field_of_a_class_comes_back_as_that_field():
    breed = WrappedClass(clazz=Dog).get_field(name="breed")

    assert from_json(json.loads(json.dumps(to_json(breed)))) == breed


def test_a_serializer_for_exactly_a_dataclass_comes_before_the_dataclass_serializer():
    assert (
        JSONSerializableTypeRegistry().get_external_serializer(clazz=WrappedField)
        is WrappedFieldJSONSerializer
    )
