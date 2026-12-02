"""
Tests of the types ORMatic stores by default and of the type mappings a caller gives.
"""

from __future__ import annotations


import datetime
import decimal
import fractions
import ipaddress
import pathlib
import re
import zoneinfo

import numpy as np
import pytest
from sqlalchemy import select

from krrood.adapters.seed_sequence import ComparableSeedSequence
from krrood.class_diagrams.class_diagram import ClassDiagram
from krrood.ormatic.custom_types import NumpyType, ZoneInfoType
from krrood.ormatic.default_type_mappings import DefaultTypeMapping
from krrood.ormatic.data_access_objects.helper import (
    get_data_access_object_class,
    to_dao,
)
from krrood.ormatic.exceptions import ZoneInfoWithoutKey
from krrood.ormatic.helper import OrmaticInterfaceInformation
from krrood.ormatic.ormatic import ORMatic
from krrood.ormatic.type_dict import TypeDict
from ..dataset.single_value_classes import *

# %% helpers


def store_and_load(original, session):
    """
    Write an object to the database and read it back, bypassing the session cache.

    :param original: The object to store.
    :param session: The session to store it with.
    :return: The object rebuilt from the database row.
    """
    session.add(to_dao(original))
    session.commit()
    session.expire_all()
    return (
        session.scalars(select(get_data_access_object_class(type(original))))
        .one()
        .from_dao()
    )


# %% round trips

ROUND_TRIP_CASES = [
    StoredDate(value=datetime.date(2026, 9, 29)),
    StoredTime(value=datetime.time(12, 30, 15, 123)),
    StoredTimedelta(value=datetime.timedelta(days=1, seconds=5, microseconds=7)),
    StoredDecimal(value=decimal.Decimal("3.25")),
    StoredDateTime(value=datetime.datetime(2026, 9, 29, 12, 0, 1, 5)),
    StoredTimezone(value=datetime.timezone(datetime.timedelta(hours=2))),
    StoredTimezone(value=datetime.timezone(datetime.timedelta(hours=-3), "BRT")),
    StoredZoneInfo(value=zoneinfo.ZoneInfo("Europe/Berlin")),
    StoredPurePath(value=pathlib.PurePosixPath("/a/b")),
    StoredPurePath(value=pathlib.PureWindowsPath("C:/a/b")),
    StoredIPv4Address(value=ipaddress.IPv4Address("10.0.0.1")),
    StoredIPv6Address(value=ipaddress.IPv6Address("::1")),
    StoredIPv4Network(value=ipaddress.IPv4Network("10.0.0.0/8")),
    StoredIPv6Network(value=ipaddress.IPv6Network("2001:db8::/32")),
    StoredFraction(value=fractions.Fraction(1, 3)),
    StoredComplex(value=1.5 - 2j),
    StoredByteArray(value=bytearray(b"\x00\x01abc")),
    StoredRange(value=range(1, 10, 2)),
    StoredSlice(value=slice(1, None, -1)),
    StoredPattern(value=re.compile("a+b", re.IGNORECASE)),
    StoredFloat16(value=np.float16(1.5)),
    StoredFloat32(value=np.float32(0.1)),
    StoredFloat64(value=np.float64(0.1)),
    StoredInt8(value=np.int8(-8)),
    StoredInt16(value=np.int16(-16)),
    StoredInt32(value=np.int32(-32)),
    StoredInt64(value=np.int64(-(2**62))),
    StoredUInt8(value=np.uint8(255)),
    StoredUInt16(value=np.uint16(65535)),
    StoredUInt32(value=np.uint32(2**32 - 1)),
    StoredBool(value=np.bool_(True)),
    StoredDatetime64(value=np.datetime64("2026-09-29")),
    StoredDatetime64(value=np.datetime64("2026-09-29T12:00:00.000000001")),
]


@pytest.mark.parametrize(
    "original", ROUND_TRIP_CASES, ids=[repr(case) for case in ROUND_TRIP_CASES]
)
def test_value_survives_a_database_round_trip(original, session, database):
    reconstructed = store_and_load(original, session)

    assert reconstructed == original
    assert type(reconstructed.value) is type(original.value)


def seed_sequence_state(seed_sequence: np.random.SeedSequence) -> tuple:
    """
    :param seed_sequence: A seed sequence, which compares by identity.
    :return: What the numbers of the sequence and of its children depend on.
    """
    return (
        seed_sequence.entropy,
        seed_sequence.spawn_key,
        seed_sequence.pool_size,
        seed_sequence.n_children_spawned,
    )


@pytest.mark.parametrize(
    "seed_sequence",
    [
        np.random.SeedSequence(69),
        np.random.SeedSequence(),
        np.random.SeedSequence([1, 2, 3], spawn_key=(4, 5)),
        np.random.SeedSequence(69).spawn(3)[2],
    ],
    ids=["integer", "entropy of the system", "list of integers", "spawned child"],
)
def test_seed_sequence_survives_a_database_round_trip(seed_sequence, session, database):
    """
    A seed sequence compares by identity, so the round trip is checked on its state and
    on the numbers it generates.
    """
    reconstructed = store_and_load(StoredSeedSequence(value=seed_sequence), session)

    assert type(reconstructed.value) is np.random.SeedSequence
    assert seed_sequence_state(reconstructed.value) == seed_sequence_state(
        seed_sequence
    )
    np.testing.assert_array_equal(
        reconstructed.value.generate_state(4), seed_sequence.generate_state(4)
    )


def test_comparable_seed_sequence_is_loaded_as_itself(session, database):
    """
    The stored JSON names the class, so a comparable seed sequence is loaded as one and
    equals the one stored.
    """
    original = ComparableSeedSequence(69, spawn_key=(1,))

    reconstructed = store_and_load(StoredSeedSequence(value=original), session)

    assert type(reconstructed.value) is ComparableSeedSequence
    assert reconstructed.value == original


def test_timezone_keeps_its_name(session, database):
    original = StoredTimezone(
        value=datetime.timezone(datetime.timedelta(hours=-3), "BRT")
    )

    reconstructed = store_and_load(original, session)

    assert reconstructed.value.tzname(None) == original.value.tzname(None)


def test_datetime64_keeps_its_unit(session, database):
    original = StoredDatetime64(value=np.datetime64("2026-09-29T12:00:00.000000001"))

    reconstructed = store_and_load(original, session)

    assert np.datetime_data(reconstructed.value.dtype) == np.datetime_data(
        original.value.dtype
    )


# %% timezone-aware datetimes


def test_timezone_aware_datetime_is_stored_as_the_same_instant_in_utc(
    session, database
):
    """
    SQLite keeps no timezone, so the instant comes back as naive UTC.
    """
    offset = datetime.timezone(datetime.timedelta(hours=2))
    original = StoredDateTime(
        value=datetime.datetime(2026, 9, 29, 12, 0, tzinfo=offset)
    )

    reconstructed = store_and_load(original, session)

    assert reconstructed.value == original.value.astimezone(
        datetime.timezone.utc
    ).replace(tzinfo=None)


def test_naive_datetime_stays_naive(session, database):
    original = StoredDateTime(value=datetime.datetime(2026, 9, 29, 12, 0))

    reconstructed = store_and_load(original, session)

    assert reconstructed.value.tzinfo is None


# %% lists of values stored as JSON


def test_list_of_values_with_a_json_serializer_survives_a_round_trip(session, database):
    original = StoredRanges(values=[range(3), range(1, 10, 2)])

    reconstructed = store_and_load(original, session)

    assert reconstructed == original


# %% numpy arrays


@pytest.mark.parametrize(
    "array",
    [
        np.arange(6, dtype=np.float32).reshape(2, 3),
        np.array([[1, 2], [3, 4]], dtype=np.int64),
        np.array([True, False]),
        np.zeros((0, 4)),
    ],
    ids=["float32 matrix", "int64 matrix", "bool vector", "empty"],
)
def test_array_keeps_its_values_shape_and_dtype(array, session, database):
    reconstructed = store_and_load(StoredArray(value=array), session)

    np.testing.assert_array_equal(reconstructed.value, array)
    assert reconstructed.value.shape == array.shape
    assert reconstructed.value.dtype == array.dtype


def test_array_typed_with_its_element_type_survives_a_round_trip(session, database):
    """
    A field hinted with a parametrized :data:`numpy.typing.NDArray` is stored like one
    hinted :class:`numpy.ndarray`.
    """
    array = np.arange(6, dtype=np.float64).reshape(2, 3)

    reconstructed = store_and_load(StoredTypedArray(value=array), session)

    np.testing.assert_array_equal(reconstructed.value, array)
    assert reconstructed.value.dtype == array.dtype


@pytest.mark.parametrize(
    "array_holder_class", [StoredAliasedArray, StoredAliasedTypedArray]
)
def test_array_typed_with_a_type_alias_survives_a_round_trip(
    array_holder_class, session, database
):
    """
    A field hinted with a type alias of :class:`numpy.ndarray`, parametrized or not, is
    stored like one hinted :class:`numpy.ndarray`.
    """
    array = np.arange(6, dtype=np.float64).reshape(2, 3)

    reconstructed = store_and_load(array_holder_class(value=array), session)

    np.testing.assert_array_equal(reconstructed.value, array)
    assert reconstructed.value.dtype == array.dtype


# %% values that cannot be stored


def test_zone_info_without_a_key_is_rejected():
    with open(pathlib.Path(zoneinfo.TZPATH[0]) / "Europe" / "Berlin", "rb") as file:
        zone = zoneinfo.ZoneInfo.from_file(file)

    with pytest.raises(ZoneInfoWithoutKey):
        ZoneInfoType().process_bind_param(zone, dialect=None)


# %% given type mappings


def test_given_type_mapping_is_kept_over_the_default():
    ormatic = ORMatic(
        class_dependency_graph=ClassDiagram(classes=[]),
        interface_information=OrmaticInterfaceInformation(
            type_mappings=TypeDict(_dict={np.ndarray: NumpyType})
        ),
    )

    assert ormatic.type_mappings[np.ndarray] is NumpyType


@pytest.mark.parametrize(
    "default",
    list(DefaultTypeMapping),
    ids=[default.name for default in DefaultTypeMapping],
)
def test_default_type_mapping_is_used_when_none_is_given(default):
    ormatic = ORMatic(class_dependency_graph=ClassDiagram(classes=[]))

    type_mappings = dict(ormatic.type_mappings.items())

    assert type_mappings[default.python_type] is default.column_type
