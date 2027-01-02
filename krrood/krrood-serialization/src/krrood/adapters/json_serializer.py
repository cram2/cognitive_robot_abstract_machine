"""
Converts objects and the types they hold to and from JSON.
"""

from __future__ import annotations

import base64
import enum
import inspect
import pathlib
import re
import uuid
import weakref
from datetime import datetime, timedelta, timezone
from abc import ABC, abstractmethod
from dataclasses import dataclass, fields, is_dataclass
from dataclasses import field
from typing_extensions import Dict, Any, Self, Union, TypeVar, TypeAlias, TYPE_CHECKING

import numpy as np

from krrood.adapters.exceptions import (
    MissingTypeError,
    InvalidTypeFormatError,
    UnknownModuleError,
    ClassNotFoundError,
    ClassNotSerializableError,
    ObjectArraySerializationError,
    StructuredArraySerializationError,
)
from krrood.adapters.json_field import JSONField
from krrood.adapters.keyword_argument import SerializationKeywordArgument
from krrood.class_diagrams.attribute_introspector import DataclassOnlyIntrospector
from krrood.class_diagrams.class_diagram import WrappedClass
from krrood.class_diagrams.collection_kind import CollectionKind
from krrood.class_diagrams.leaf_kind import LeafKind
from krrood.class_diagrams.wrapped_field import WrappedField
from krrood.patterns.has_generic import HasGeneric
from krrood.singleton import SingletonMeta
from krrood.utils import (
    get_full_class_name,
    recursive_subclasses,
    resolve_class_from_full_name as _resolve_class_from_full_name,
    shortest_inheritance_path_length,
)

JSON_DICT_TYPE = Dict[str, Any]  # Commonly referred JSON dict
JSON_RETURN_TYPE = Union[
    JSON_DICT_TYPE, list[Any], *LeafKind.JSON_SCALAR.value
]  # Commonly referred JSON types
if TYPE_CHECKING:
    JSONData: TypeAlias = JSON_RETURN_TYPE
else:

    class JSONData:
        """
        Represents raw JSON data.

        Use this type for type hints when you want to tell KRROOD that something is JSON
        data that should not be further processed (e.g. by from_json()).
        """


def resolve_class_from_full_name(fully_qualified_class_name: str) -> type:
    """
    Import and return the class named by a fully qualified name of the form
    ``"module.submodule.ClassName"``, as written by
    :func:`~krrood.utils.get_full_class_name`.

    Delegates the resolution itself to :func:`krrood.utils.resolve_class_from_full_name`
    (also used by :class:`~krrood.ormatic.custom_types.TypeType`) and translates its
    failures into the JSON-specific exceptions callers of this module expect.

    :param fully_qualified_class_name: The fully qualified class name.
    :return: The resolved class.
    """
    try:
        return _resolve_class_from_full_name(fully_qualified_class_name)
    except ValueError as exc:
        raise InvalidTypeFormatError(
            invalid_type_value=fully_qualified_class_name
        ) from exc
    except ModuleNotFoundError as exc:
        module_name = fully_qualified_class_name.rsplit(".", 1)[0]
        raise UnknownModuleError(module_name=module_name) from exc
    except AttributeError as exc:
        module_name, class_name = fully_qualified_class_name.rsplit(".", 1)
        raise ClassNotFoundError(
            class_name=class_name, module_name=module_name
        ) from exc


@dataclass(kw_only=True)
class JSONSerializableTypeRegistry(metaclass=SingletonMeta):
    """
    Singleton registry for custom serializers and deserializers.

    Use this registry when you need to add custom JSON serialization/deserialization
    logic for a type where you cannot control its inheritance.
    """

    _external_serializers: weakref.WeakKeyDictionary[
        type, type[ExternalClassJSONSerializer]
    ] = field(default_factory=weakref.WeakKeyDictionary, init=False, repr=False)
    """
    The serializer found for each class looked up since the last serializer was defined.
    """

    def forget_external_serializers(self) -> None:
        """
        Search anew for the serializer of every class, as a newly defined serializer may
        suit it better than the one found before.
        """
        self._external_serializers = weakref.WeakKeyDictionary()

    def get_external_serializer(
        self, *, clazz: type
    ) -> type[ExternalClassJSONSerializer]:
        """
        Get the external serializer for the given class.

        A serializer for exactly the class comes first, then one that matches it by its
        shape, such as the one for any dataclass, then the serializer of the closest
        superclass.

        :param clazz: The class to get the serializer for.
        :return: The serializer class.
        """
        if issubclass(clazz, enum.Enum):
            return EnumJSONSerializer

        # A serializer defined during the search replaces this dictionary, so what the
        # search finds is not remembered beyond it.
        external_serializers = self._external_serializers
        external_serializer = external_serializers.get(clazz)
        if external_serializer is None:
            external_serializer = self._search_external_serializer(clazz=clazz)
            external_serializers[clazz] = external_serializer
        return external_serializer

    def _search_external_serializer(
        self, *, clazz: type
    ) -> type[ExternalClassJSONSerializer]:
        """
        :param clazz: The class to get the serializer for, which is no enum.
        :return: The serializer :meth:`get_external_serializer` prefers among all that
            are defined.
        :raises ClassNotSerializableError: If none suits the class.
        """
        serializers = recursive_subclasses(ExternalClassJSONSerializer)
        for serializer in serializers:
            if serializer.original_class() is clazz:
                return serializer

        distances = {}  # mapping of subclasses to the distance to the clazz

        for subclass in serializers:
            if subclass.matches_generic_type(clazz=clazz):
                return subclass
            else:
                distance = shortest_inheritance_path_length(
                    clazz, subclass.original_class()
                )
                if distance is not None:
                    distances[subclass] = distance

        if not distances:
            raise ClassNotSerializableError(clazz=clazz)
        else:
            return min(distances, key=distances.get)

    def has_type_specific_serializer(self, *, clazz: type) -> bool:
        """
        Whether a serializer is registered for the class or one of its superclasses.

        Serializers that match classes by their shape, such as the one for any dataclass,
        do not count.

        :param clazz: The class to check.
        :return: True if a serializer is registered for the class hierarchy.
        """
        return inspect.isclass(clazz) and any(
            inspect.isclass(serializer.original_class())
            and issubclass(clazz, serializer.original_class())
            for serializer in recursive_subclasses(ExternalClassJSONSerializer)
        )


class SubclassJSONSerializer:
    """
    Class for automatic (de)serialization of subclasses using importlib.

    Stores the fully qualified class name in
    :attr:`~krrood.adapters.json_field.JSONField.TYPE` during serialization and imports
    that class during deserialization.
    """

    def to_json(self, **kwargs) -> dict[str, Any]:
        """
        :param kwargs: Keyword arguments to hand on to the ``to_json`` calls for the
            values this object holds.
        :return: The JSON dict
        """
        return {JSONField.TYPE: get_full_class_name(self.__class__)}

    @classmethod
    def _from_json(cls, *, data: dict[str, Any], **kwargs) -> Self:
        """
        Create an instance from a json dict.

        This method is called from the from_json method after the correct subclass is
        determined and should be overwritten by the subclass.

        :param data: The JSON dict
        :param kwargs: Additional keyword arguments to pass to the constructor of the
            subclass.
        :return: The deserialized object
        """
        raise NotImplementedError()

    @classmethod
    def from_json(cls, *, data: dict[str, Any], **kwargs) -> Self:
        """
        Create the correct instanceof the subclass from a json dict.

        :param data: The json dict
        :param kwargs: Additional keyword arguments to pass to the constructor of the
            subclass.
        :return: The correct instance of the subclass
        """
        if isinstance(data, LeafKind.JSON_SCALAR.value):
            return data

        if isinstance(data, CollectionKind.ELEMENT_SEQUENCE.value):
            return [from_json(d, **kwargs) for d in data]

        fully_qualified_class_name = data.get(JSONField.TYPE)
        if not fully_qualified_class_name:
            raise MissingTypeError()

        target_cls = resolve_class_from_full_name(fully_qualified_class_name)

        if data.get(JSONField.IS_CLASS, False):
            return ClassJSONSerializer.from_json(data=data, clazz=target_cls, **kwargs)

        if issubclass(target_cls, SubclassJSONSerializer):
            return target_cls._from_json(data=data, **kwargs)

        external_json_deserializer = (
            JSONSerializableTypeRegistry().get_external_serializer(clazz=target_cls)
        )

        return external_json_deserializer.from_json(
            data=data, clazz=target_cls, **kwargs
        )

    def update_from_json_diff(
        self, *, diffs: list[JSONAttributeDiff], **kwargs
    ) -> None:
        """
        Update the current object from a list of shallow diffs.

        :param diffs: The shallow diffs to apply.
        :param kwargs: Additional keyword arguments to pass to the constructor of the
            subclass.
        """
        for diff in diffs:
            self._apply_diff(diff=diff, **kwargs)

    def _apply_diff(self, *, diff: JSONAttributeDiff, **kwargs) -> None:
        """
        Apply a single diff to the current object.

        :param diff: The diff to apply.
        """
        current_value = getattr(self, diff.attribute_name)
        if isinstance(current_value, list):
            diff.apply_to_list(
                items=current_value,
                removed_items=[
                    from_json(item, **kwargs) for item in diff.removed_values
                ],
                added_items=[from_json(item, **kwargs) for item in diff.added_values],
            )
        else:
            setattr(
                self,
                diff.attribute_name,
                from_json(diff.added_values[0], **kwargs),
            )


def from_json(data: dict[str, Any], **kwargs) -> SubclassJSONSerializer | Any:
    """
    Deserialize a JSON dict to an object.

    :param data: The JSON string
    :return: The deserialized object
    """
    return SubclassJSONSerializer.from_json(data=data, **kwargs)


def to_json(obj: SubclassJSONSerializer | Any, **kwargs) -> JSON_RETURN_TYPE:
    """
    Serialize an object to a JSON dict.

    :param obj: The object to convert to json
    :param kwargs: Keyword arguments handed on to every nested ``to_json`` call, for
        example a :class:`ReferenceWriter`.
    :return: The JSON string
    """
    if isinstance(obj, dict):
        json_type = obj.get(JSONField.TYPE, None)
        if json_type is not None:
            return obj

    # An enum member that is also a str or an int would pass as a leaf value and lose
    # its enum type on the way back, so enums are checked first.
    if isinstance(obj, enum.Enum):
        return EnumJSONSerializer.to_json(instance=obj)

    if isinstance(obj, LeafKind.JSON_SCALAR.value):
        return obj

    if isinstance(obj, CollectionKind.ELEMENT_SEQUENCE.value):
        return [to_json(item, **kwargs) for item in obj]

    reference_writer = ReferenceWriter.find_for(obj=obj, to_json_kwargs=kwargs)
    if reference_writer is not None:
        return reference_writer.write_reference(obj=obj)

    if isinstance(obj, SubclassJSONSerializer):
        return obj.to_json(**kwargs)

    if inspect.isclass(obj):
        return ClassJSONSerializer.to_json(instance=obj, **kwargs)

    registered_json_serializer = JSONSerializableTypeRegistry().get_external_serializer(
        clazz=type(obj)
    )

    return registered_json_serializer.to_json(instance=obj, **kwargs)


class AttributeDiffJSONKey(enum.StrEnum):
    """
    The keys of the JSON a shallow attribute diff is serialized to.
    """

    ATTRIBUTE_NAME = "attribute_name"
    """
    The name of the attribute the diff describes.
    """

    ADDED_VALUES = "added_values"
    """
    The values the diff appends to the attribute.
    """

    REMOVED_VALUES = "removed_values"
    """
    The values the diff takes out of the attribute.
    """


@dataclass(kw_only=True)
class JSONAttributeDiff(SubclassJSONSerializer):
    """
    A class representing a shallow diff for JSON-serializable keyword arguments.
    """

    attribute_name: str = field(kw_only=True)
    """
    The name of the attribute that has changed.
    """

    added_values: list[JSONData] = field(default_factory=list)
    """
    The items that have been added to the attribute, appended at its end.
    """

    removed_values: list[JSONData] = field(default_factory=list)
    """
    The items that have been removed from the attribute, each taking out its last equal
    occurrence.
    """

    def apply_to_list(
        self, *, items: list[Any], removed_items: list[Any], added_items: list[Any]
    ) -> None:
        """
        Applies the diff to a list, given its removed and added values as objects.

        Each removed item takes out its last equal occurrence and is skipped if the list
        does not contain it. Added items are appended.

        :param items: The list to change.
        :param removed_items: The deserialized :attr:`removed_values`.
        :param added_items: The deserialized :attr:`added_values`.
        """
        for removed_item in removed_items:
            positions = [
                position for position, item in enumerate(items) if item == removed_item
            ]
            if positions:
                del items[positions[-1]]
        items.extend(added_items)

    def to_json(self, **kwargs) -> dict[str, Any]:
        return {
            JSONField.TYPE: get_full_class_name(self.__class__),
            AttributeDiffJSONKey.ATTRIBUTE_NAME: self.attribute_name,
            AttributeDiffJSONKey.REMOVED_VALUES: self.removed_values,
            AttributeDiffJSONKey.ADDED_VALUES: self.added_values,
        }

    @classmethod
    def _from_json(cls, *, data: dict[str, Any], **kwargs) -> Self:
        return cls(
            attribute_name=data[AttributeDiffJSONKey.ATTRIBUTE_NAME],
            removed_values=data[AttributeDiffJSONKey.REMOVED_VALUES],
            added_values=data[AttributeDiffJSONKey.ADDED_VALUES],
        )


def shallow_diff_json(
    original_json: dict[str, Any], new_json: dict[str, Any], **kwargs
) -> list[JSONAttributeDiff]:
    """
    Create a shallow diff between two JSON dicts.

    Result describes the changes that need to be applied to first json to get second
    json.
    :param original_json: The original JSON dict.
    :param new_json: The new JSON dict.
    :return: List of JSONAttributeDiff describing the changes that need to be applied to
        first json to get second json.
    """
    all_keys = original_json.keys() | new_json.keys()
    diffs: list[JSONAttributeDiff] = [
        diff
        for key in all_keys
        if (diff := _compute_attribute_diff(original_json, new_json, key, **kwargs))
        is not None
    ]
    return diffs


def _compute_attribute_diff(
    original_json: Any, new_json: Any, key: str, **kwargs
) -> JSONAttributeDiff | None:
    """
    Compute the attribute diff for a single key between two JSON dicts.

    :param original_json: The original JSON dict.
    :param new_json: The new JSON dict.
    :param key: The key to compute the diff for. :return JSONAttributeDiff describing
        the changes that need to be applied to first json to get second json for a
        specific key.
    """
    original_values = original_json.get(key)
    new_values = new_json.get(key)

    if not isinstance(original_values, CollectionKind.ELEMENT_SEQUENCE.value):
        if original_values == new_values:
            return None
        return JSONAttributeDiff(
            attribute_name=key,
            added_values=[new_values],
            removed_values=[original_values],
        )

    remove = list(original_values)
    add = []
    for new_value in new_values:
        if new_value in remove:
            remove.remove(new_value)
        else:
            add.append(new_value)
    if not (add or remove):
        return None
    return JSONAttributeDiff(
        attribute_name=key, added_values=add, removed_values=remove
    )


T = TypeVar("T")


@dataclass(kw_only=True)
class ExternalClassJSONSerializer(HasGeneric[T], ABC):
    """
    ABC for all added JSON de/serializers that are outside the control of your classes.

    Create a new subclass of this class pointing to your original class whenever you
    can't change its inheritance path to `SubclassJSONSerializer`.
    """

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """
        Make the new serializer known to :class:`JSONSerializableTypeRegistry`.
        """
        super().__init_subclass__(**kwargs)
        JSONSerializableTypeRegistry().forget_external_serializers()

    @classmethod
    def to_json(cls, *, instance: Any, **kwargs) -> dict[str, Any]:
        """
        Convert an object to a JSON serializable dictionary.

        :param instance: The object to convert.
        :param kwargs: Keyword arguments to hand on to the ``to_json`` calls for the
            values the object holds.
        :return: The JSON serializable dictionary.
        """

    @classmethod
    def from_json(cls, *, data: dict[str, Any], clazz: type[T], **kwargs) -> Any:
        """
        Create a class instance from a JSON serializable dictionary.

        :param data: The JSON serializable dictionary.
        :param clazz: The class type to instantiate.
        :param kwargs: Additional keyword arguments for instantiation.
        :return: The instantiated class object.
        """

    @classmethod
    def matches_generic_type(cls, *, clazz: type) -> bool:
        """
        Determines if the provided class type matches the original class type.

        :param clazz: The class type to compare against the original class type.
        :return: A boolean value indicating whether the provided class type matches the
            original class type.
        """
        return cls.original_class() == clazz


ReferencedType = TypeVar("ReferencedType")


@dataclass(kw_only=True)
class ReferenceWriter(SerializationKeywordArgument, HasGeneric[ReferencedType], ABC):
    """
    Writes the objects of the type it is bound to as references, because whoever reads
    the document already has them.

    Passed through the keyword arguments of ``to_json``, it replaces such an object with
    its reference wherever the object sits in the document.
    """

    @classmethod
    def find_for(
        cls, *, obj: Any, to_json_kwargs: dict[str, Any]
    ) -> ReferenceWriter | None:
        """
        :param obj: The object about to be serialized.
        :param to_json_kwargs: The keyword arguments of the ``to_json`` call.
        :return: The reference writer among the keyword arguments that writes the object
            as a reference, if there is one.
        """
        for value in to_json_kwargs.values():
            if isinstance(value, ReferenceWriter) and isinstance(
                obj, value.original_class()
            ):
                return value
        return None

    @abstractmethod
    def write_reference(self, *, obj: ReferencedType) -> dict[str, Any]:
        """
        :param obj: The object to refer to.
        :return: The JSON the document holds in place of the object.
        """


class UUIDJSONKey(enum.StrEnum):
    """
    The keys of the JSON a UUID is serialized to.
    """

    VALUE = "value"
    """
    The UUID, in the form :class:`~uuid.UUID` reads back.
    """


@dataclass(kw_only=True)
class UUIDJSONSerializer(ExternalClassJSONSerializer[uuid.UUID]):
    @classmethod
    def to_json(cls, *, instance: uuid.UUID, **kwargs) -> dict[str, Any]:
        return {
            JSONField.TYPE: get_full_class_name(type(instance)),
            UUIDJSONKey.VALUE: str(instance),
        }

    @classmethod
    def from_json(
        cls, *, data: dict[str, Any], clazz: type[uuid.UUID], **kwargs
    ) -> uuid.UUID:
        return clazz(data[UUIDJSONKey.VALUE])


class TimedeltaJSONKey(enum.StrEnum):
    """
    The keys of the JSON a duration is serialized to.
    """

    DAYS = "days"
    """
    The whole days of the duration.
    """

    SECONDS = "seconds"
    """
    The seconds of the duration beyond its whole days.
    """

    MICROSECONDS = "microseconds"
    """
    The microseconds of the duration beyond its whole seconds.
    """


@dataclass(kw_only=True)
class TimedeltaJSONSerializer(ExternalClassJSONSerializer[timedelta]):
    """
    External JSON serializer for durations.

    Stored as the three components a duration normalises itself to, so a value survives
    the round trip exactly rather than through a float of seconds.
    """

    @classmethod
    def to_json(cls, *, instance: timedelta, **kwargs) -> dict[str, Any]:
        return {
            JSONField.TYPE: get_full_class_name(type(instance)),
            TimedeltaJSONKey.DAYS: instance.days,
            TimedeltaJSONKey.SECONDS: instance.seconds,
            TimedeltaJSONKey.MICROSECONDS: instance.microseconds,
        }

    @classmethod
    def from_json(
        cls, *, data: dict[str, Any], clazz: type[timedelta], **kwargs
    ) -> timedelta:
        return clazz(
            days=data[TimedeltaJSONKey.DAYS],
            seconds=data[TimedeltaJSONKey.SECONDS],
            microseconds=data[TimedeltaJSONKey.MICROSECONDS],
        )


class DatetimeJSONKey(enum.StrEnum):
    """
    The keys of the JSON a point in time is serialized to.
    """

    ISO_FORMAT = "iso_format"
    """
    The point in time in ISO 8601, with its offset from UTC where it has one.
    """


@dataclass(kw_only=True)
class DatetimeJSONSerializer(ExternalClassJSONSerializer[datetime]):
    """
    External JSON serializer for points in time, naive or aware, to the microsecond.

    .. note:: An aware point in time comes back with a fixed offset from UTC, so the name
        of its timezone, such as a :class:`zoneinfo.ZoneInfo` key, is not kept.
    """

    @classmethod
    def to_json(cls, *, instance: datetime, **kwargs: Any) -> dict[str, Any]:
        """
        :param instance: The point in time.
        :return: Its type and its ISO 8601 form.
        """
        return {
            JSONField.TYPE: get_full_class_name(type(instance)),
            DatetimeJSONKey.ISO_FORMAT: instance.isoformat(),
        }

    @classmethod
    def from_json(
        cls, *, data: dict[str, Any], clazz: type[datetime], **kwargs: Any
    ) -> datetime:
        """
        :param data: The JSON :meth:`to_json` wrote.
        :param clazz: The class of the point in time.
        :return: The point in time read from its ISO 8601 form.
        """
        return clazz.fromisoformat(data[DatetimeJSONKey.ISO_FORMAT])


class TimezoneJSONKey(enum.StrEnum):
    """
    The keys of the JSON a fixed-offset timezone is serialized to.
    """

    OFFSET = "offset"
    """
    The offset from UTC.
    """

    NAME = "name"
    """
    The name the timezone was created with, or None.
    """


@dataclass(kw_only=True)
class TimezoneJSONSerializer(ExternalClassJSONSerializer[timezone]):
    """
    External JSON serializer for fixed-offset timezones, which keeps the name they were
    created with.
    """

    @classmethod
    def to_json(cls, *, instance: timezone, **kwargs) -> dict[str, Any]:
        offset, *name = instance.__getinitargs__()
        return {
            JSONField.TYPE: get_full_class_name(type(instance)),
            TimezoneJSONKey.OFFSET: to_json(offset, **kwargs),
            TimezoneJSONKey.NAME: name[0] if name else None,
        }

    @classmethod
    def from_json(
        cls, *, data: dict[str, Any], clazz: type[timezone], **kwargs
    ) -> timezone:
        offset = from_json(data[TimezoneJSONKey.OFFSET], **kwargs)
        name = data[TimezoneJSONKey.NAME]
        if name is None:
            return clazz(offset)
        return clazz(offset, name)


class PurePathJSONKey(enum.StrEnum):
    """
    The keys of the JSON a path is serialized to.
    """

    PATH = "path"
    """
    The path as text.
    """


@dataclass(kw_only=True)
class PurePathJSONSerializer(ExternalClassJSONSerializer[pathlib.PurePath]):
    """
    External JSON serializer for paths of any flavour.
    """

    @classmethod
    def to_json(cls, *, instance: pathlib.PurePath, **kwargs) -> dict[str, Any]:
        return {
            JSONField.TYPE: get_full_class_name(type(instance)),
            PurePathJSONKey.PATH: str(instance),
        }

    @classmethod
    def from_json(
        cls, *, data: dict[str, Any], clazz: type[pathlib.PurePath], **kwargs
    ) -> pathlib.PurePath:
        return clazz(data[PurePathJSONKey.PATH])


class RangeJSONKey(enum.StrEnum):
    """
    The keys of the JSON a range or slice is serialized to.
    """

    START = "start"
    """
    The first index.
    """

    STOP = "stop"
    """
    The index the range or slice ends before.
    """

    STEP = "step"
    """
    The distance between consecutive indices.
    """


@dataclass(kw_only=True)
class RangeJSONSerializer(ExternalClassJSONSerializer[range]):
    """
    External JSON serializer for ranges of integers.
    """

    @classmethod
    def to_json(cls, *, instance: range, **kwargs) -> dict[str, Any]:
        return {
            JSONField.TYPE: get_full_class_name(type(instance)),
            RangeJSONKey.START: instance.start,
            RangeJSONKey.STOP: instance.stop,
            RangeJSONKey.STEP: instance.step,
        }

    @classmethod
    def from_json(cls, *, data: dict[str, Any], clazz: type[range], **kwargs) -> range:
        return clazz(
            data[RangeJSONKey.START], data[RangeJSONKey.STOP], data[RangeJSONKey.STEP]
        )


@dataclass(kw_only=True)
class SliceJSONSerializer(ExternalClassJSONSerializer[slice]):
    """
    External JSON serializer for slices, whose bounds are serialized with
    :func:`to_json`.
    """

    @classmethod
    def to_json(cls, *, instance: slice, **kwargs) -> dict[str, Any]:
        return {
            JSONField.TYPE: get_full_class_name(type(instance)),
            RangeJSONKey.START: to_json(instance.start, **kwargs),
            RangeJSONKey.STOP: to_json(instance.stop, **kwargs),
            RangeJSONKey.STEP: to_json(instance.step, **kwargs),
        }

    @classmethod
    def from_json(cls, *, data: dict[str, Any], clazz: type[slice], **kwargs) -> slice:
        return clazz(
            from_json(data[RangeJSONKey.START], **kwargs),
            from_json(data[RangeJSONKey.STOP], **kwargs),
            from_json(data[RangeJSONKey.STEP], **kwargs),
        )


@dataclass(kw_only=True)
class DictJSONSerializer(ExternalClassJSONSerializer[dict]):
    """
    External JSON serializer for dictionaries.

    Keys and values are serialized with :func:`to_json` as two lists in the
    dictionary's order, so keys that a JSON object cannot hold, such as integers or
    enum members, read back with their own type.
    """

    @classmethod
    def to_json(cls, *, instance: dict, **kwargs: Any) -> dict[str, Any]:
        """
        :meth:`ExternalClassJSONSerializer.to_json` for a dictionary, whose keys and
        values are written as two lists in its order.
        """
        return {
            JSONField.TYPE: get_full_class_name(type(instance)),
            JSONField.KEYS: [to_json(key, **kwargs) for key in instance.keys()],
            JSONField.VALUES: [to_json(value, **kwargs) for value in instance.values()],
        }

    @classmethod
    def from_json(
        cls, *, data: dict[str, Any], clazz: type[dict], **kwargs: Any
    ) -> dict:
        """
        :meth:`ExternalClassJSONSerializer.from_json` for a dictionary written by
        :meth:`to_json`.
        """
        result = clazz()
        result.update(
            zip(
                [from_json(key, **kwargs) for key in data[JSONField.KEYS]],
                [from_json(value, **kwargs) for value in data[JSONField.VALUES]],
            )
        )
        return result


class PatternJSONKey(enum.StrEnum):
    """
    The keys of the JSON a compiled regular expression is serialized to.
    """

    PATTERN = "pattern"
    """
    The source of the regular expression.
    """

    FLAGS = "flags"
    """
    The flags the regular expression was compiled with.
    """


@dataclass(kw_only=True)
class PatternJSONSerializer(ExternalClassJSONSerializer[re.Pattern]):
    """
    External JSON serializer for compiled regular expressions over text.
    """

    @classmethod
    def to_json(cls, *, instance: re.Pattern, **kwargs) -> dict[str, Any]:
        return {
            JSONField.TYPE: get_full_class_name(type(instance)),
            PatternJSONKey.PATTERN: instance.pattern,
            PatternJSONKey.FLAGS: instance.flags,
        }

    @classmethod
    def from_json(
        cls, *, data: dict[str, Any], clazz: type[re.Pattern], **kwargs
    ) -> re.Pattern:
        return re.compile(data[PatternJSONKey.PATTERN], data[PatternJSONKey.FLAGS])


@dataclass(kw_only=True)
class ClassJSONSerializer(ExternalClassJSONSerializer[None]):
    """
    A class that provides mechanisms for serializing and deserializing Python classes to
    and from JSON representations.
    """

    @classmethod
    def to_json(cls, *, instance: type, **kwargs) -> dict[str, Any]:
        """
        This is a special case because we need to remember that the type of the class is
        a class, not a type.

        .. note:: We can't do type(instance) because that often returns just `type`.
        """
        return {
            JSONField.TYPE: get_full_class_name(instance),
            JSONField.IS_CLASS: inspect.isclass(instance),
        }

    @classmethod
    def from_json(cls, *, data: dict[str, Any], clazz: type, **kwargs) -> type:
        return clazz


class EnumJSONKey(enum.StrEnum):
    """
    The keys of the JSON an enum member is serialized to.
    """

    MEMBER_NAME = "name"
    """
    The name of the member, which its class looks it up by.
    """


@dataclass(kw_only=True)
class EnumJSONSerializer(ExternalClassJSONSerializer[enum.Enum]):
    @classmethod
    def to_json(cls, *, instance: enum.Enum, **kwargs) -> dict[str, Any]:
        return {
            JSONField.TYPE: get_full_class_name(type(instance)),
            EnumJSONKey.MEMBER_NAME: instance.name,
        }

    @classmethod
    def from_json(
        cls, *, data: dict[str, Any], clazz: type[enum.Enum], **kwargs
    ) -> enum.Enum:
        return clazz[data[EnumJSONKey.MEMBER_NAME]]


class ExceptionJSONKey(enum.StrEnum):
    """
    The keys of the JSON an exception is serialized to.
    """

    MESSAGE = "value"
    """
    What the exception says, which its class is raised again with.
    """


@dataclass(kw_only=True)
class ExceptionJSONSerializer(ExternalClassJSONSerializer[Exception]):
    @classmethod
    def to_json(cls, *, instance: Exception, **kwargs) -> dict[str, Any]:
        return {
            JSONField.TYPE: get_full_class_name(type(instance)),
            ExceptionJSONKey.MESSAGE: str(instance),
        }

    @classmethod
    def from_json(
        cls, *, data: dict[str, Any], clazz: type[Exception], **kwargs
    ) -> Exception:
        return clazz(data[ExceptionJSONKey.MESSAGE])


class NumpyArrayJSONKey(enum.StrEnum):
    """
    The keys of the JSON a numpy array is serialized to.
    """

    ELEMENT_TYPE = "type"
    """
    The type the elements of the array share, with its byte order.
    """

    SHAPE = "shape"
    """
    The length of each dimension of the array.
    """

    ELEMENTS = "data"
    """
    The elements of the array in C order, as base64 of their bytes.
    """


@dataclass(kw_only=True)
class NumpyNDarrayJSONSerializer(ExternalClassJSONSerializer[np.ndarray]):
    """
    External JSON serializer for numpy ndarrays, which keeps the elements as their raw
    bytes, a fraction of the memory a list of Python numbers takes.
    """

    @classmethod
    def to_json(cls, *, instance: np.ndarray, **kwargs) -> dict[str, Any]:
        """
        :raises ObjectArraySerializationError: If the array holds Python objects.
        :raises StructuredArraySerializationError: If the array holds records.
        """
        if instance.dtype.hasobject:
            raise ObjectArraySerializationError(element_type=instance.dtype)
        if instance.dtype.fields is not None:
            raise StructuredArraySerializationError(element_type=instance.dtype)
        return {
            JSONField.TYPE: get_full_class_name(type(instance)),
            NumpyArrayJSONKey.ELEMENT_TYPE: instance.dtype.str,
            NumpyArrayJSONKey.SHAPE: list(instance.shape),
            NumpyArrayJSONKey.ELEMENTS: base64.b64encode(
                np.require(instance, requirements="C")
            ).decode("ascii"),
        }

    @classmethod
    def from_json(
        cls, *, data: dict[str, Any], clazz: type[np.ndarray], **kwargs
    ) -> np.ndarray:
        # A bytearray, unlike bytes, gives a writable array.
        return np.frombuffer(
            bytearray(base64.b64decode(data[NumpyArrayJSONKey.ELEMENTS])),
            dtype=data[NumpyArrayJSONKey.ELEMENT_TYPE],
        ).reshape(data[NumpyArrayJSONKey.SHAPE])


@dataclass(kw_only=True)
class DataclassJSONSerializer(ExternalClassJSONSerializer[None]):
    """
    Generic JSON serializer for dataclasses.

    It creates a dict where all fields are serialized using the to_json function. A
    ``list``-like field (see :attr:`CollectionKind.ELEMENT_SEQUENCE`) always serializes as a JSON
    object that also records its collection type as a fully qualified class name, so
    ``from_json`` restores that same type on the way back rather than guessing or
    defaulting to ``list``. If this is not enough, you still need to implement a custom
    serializer.
    """

    @classmethod
    def to_json(cls, *, instance: Any, **kwargs) -> dict[str, Any]:
        result = {JSONField.TYPE: get_full_class_name(type(instance))}
        introspector = DataclassOnlyIntrospector()
        for field_ in introspector.discover(owner_cls=instance.__class__):
            value = getattr(instance, field_.public_name)

            if isinstance(value, CollectionKind.ELEMENT_SEQUENCE.value):
                current_result = {
                    JSONField.COLLECTION_TYPE: get_full_class_name(type(value)),
                    JSONField.ITEMS: [to_json(item, **kwargs) for item in value],
                }
            else:
                current_result = to_json(value, **kwargs)
            result[field_.public_name] = current_result
        return result

    @classmethod
    def matches_generic_type(cls, *, clazz: type) -> bool:
        return is_dataclass(clazz)

    @classmethod
    def from_json(cls, *, data: dict[str, Any], clazz: type, **kwargs: Any) -> Self:
        """
        :meth:`ExternalClassJSONSerializer.from_json` for a dataclass: a list-like field
        restores its recorded collection class, and a dictionary field is read by
        :class:`DictJSONSerializer`.
        """
        introspector = DataclassOnlyIntrospector()
        discovered_attributes = {
            attr.field.name: attr.field
            for attr in introspector.discover(owner_cls=clazz)
        }

        init_args = {}
        post_init_args = {}

        for field_name, field_ in discovered_attributes.items():
            if field_name not in data.keys():
                continue

            current_data = data[field_name]

            if (
                isinstance(current_data, dict)
                and JSONField.COLLECTION_TYPE in current_data.keys()
                and JSONField.ITEMS in current_data.keys()
            ):
                items = [
                    from_json(item, **kwargs) for item in current_data[JSONField.ITEMS]
                ]
                collection_type = resolve_class_from_full_name(
                    current_data[JSONField.COLLECTION_TYPE]
                )
                current_result = collection_type(items)
            elif (
                isinstance(current_data, dict)
                and JSONField.KEYS in current_data.keys()
                and JSONField.VALUES in current_data.keys()
            ):
                current_result = DictJSONSerializer.from_json(
                    data=current_data, clazz=dict, **kwargs
                )
            else:
                current_result = from_json(current_data, **kwargs)

            if field_.init:
                init_args[field_name] = current_result
            else:
                post_init_args[field_name] = current_result

        instance = clazz(**init_args)
        for field_name, field_value in post_init_args.items():
            setattr(instance, field_name, field_value)
        return instance


class NumpyFloatJSONKey(enum.StrEnum):
    """
    The keys of the JSON a numpy float is serialized to.
    """

    VALUE = "value"
    """
    The number the float holds.
    """


@dataclass(kw_only=True)
class NumpyFloatJSONSerializer(ExternalClassJSONSerializer[np.float32]):
    """
    External JSON serializer for numpy floats.
    """

    @classmethod
    def to_json(cls, *, instance: np.float32, **kwargs) -> dict[str, Any]:
        return {
            JSONField.TYPE: get_full_class_name(type(instance)),
            NumpyFloatJSONKey.VALUE: float(instance),
        }

    @classmethod
    def from_json(cls, *, data: dict[str, Any], clazz: type, **kwargs) -> Self:
        return float(data[NumpyFloatJSONKey.VALUE])


class WrappedFieldJSONKey(enum.StrEnum):
    """
    The keys of the JSON a field of a class is serialized to.
    """

    OWNER = "owner"
    """
    The class the field belongs to.
    """

    FIELD = "field"
    """
    The public name of the field.
    """


@dataclass(kw_only=True)
class WrappedFieldJSONSerializer(ExternalClassJSONSerializer[WrappedField]):
    """
    External JSON serializer for a field of a class, which is loaded back as that field
    of the class wrapped on its own, outside any class diagram.
    """

    @classmethod
    def to_json(cls, *, instance: WrappedField, **kwargs: Any) -> dict[str, Any]:
        """
        :meth:`ExternalClassJSONSerializer.to_json` for a field: its class and its public
        name.
        """
        return {
            JSONField.TYPE: get_full_class_name(type(instance)),
            WrappedFieldJSONKey.OWNER: to_json(instance.clazz.clazz, **kwargs),
            WrappedFieldJSONKey.FIELD: instance.name,
        }

    @classmethod
    def from_json(
        cls, *, data: dict[str, Any], clazz: type[WrappedField], **kwargs: Any
    ) -> WrappedField:
        """
        :meth:`ExternalClassJSONSerializer.from_json` for a field: the field of that name
        of the class wrapped on its own, which equals the field in any class diagram.
        """
        owner = from_json(data[WrappedFieldJSONKey.OWNER], **kwargs)
        return WrappedClass(clazz=owner).get_field(name=data[WrappedFieldJSONKey.FIELD])
