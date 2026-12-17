"""
Tests that a member of a
:class:`~krrood.patterns.dataclass_instance_enumeration.DataclassInstanceEnum` is an
instance of the keyword-only dataclass its enumeration mixes in.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass, field, replace

import pytest

from krrood.patterns.dataclass_instance_enumeration import DataclassInstanceEnum
from krrood.patterns.exceptions import (
    MemberValueNotAnInstanceError,
    MixedInDataclassMissingError,
)

# %% enumeration under test


@dataclass(frozen=True, kw_only=True)
class KeywordOnlySettings:
    """
    Settings that take every field by keyword.
    """

    width: int
    """
    A field without a default.
    """

    label: str = "unlabelled"
    """
    A field with a default.
    """

    derived_area: int = field(init=False, default=0)
    """
    A field the initializer does not take.
    """

    def __post_init__(self) -> None:
        object.__setattr__(self, "derived_area", self.width * self.width)


class PredefinedSettings(KeywordOnlySettings, DataclassInstanceEnum):
    """
    Settings written once and referred to by name.
    """

    NARROW = KeywordOnlySettings(width=2)
    """
    Settings that keep the default label.
    """

    WIDE = KeywordOnlySettings(width=10, label="wide")
    """
    Settings that set every field.
    """


@dataclass(frozen=True, kw_only=True)
class SettingsHolder:
    """
    A dataclass whose field defaults to a member.
    """

    settings: KeywordOnlySettings = PredefinedSettings.NARROW
    """
    The settings held, defaulting to a member.
    """


# %% a member is an instance of the mixed-in dataclass


def test_member_is_an_instance_of_the_dataclass() -> None:
    """
    A member can be passed wherever the dataclass is expected.
    """
    assert isinstance(PredefinedSettings.WIDE, KeywordOnlySettings)


def test_member_holds_the_fields_it_was_written_with() -> None:
    """
    Every field of the instance written for a member, defaults and fields the
    initializer does not take included, is a field of the member.
    """
    assert (
        PredefinedSettings.NARROW.width,
        PredefinedSettings.NARROW.label,
        PredefinedSettings.NARROW.derived_area,
    ) == (
        PredefinedSettings.NARROW.value.width,
        PredefinedSettings.NARROW.value.label,
        PredefinedSettings.NARROW.value.derived_area,
    )


def test_value_is_the_instance_written() -> None:
    """
    A member's value is a plain instance of the dataclass, not the member.
    """
    assert type(PredefinedSettings.WIDE.value) is KeywordOnlySettings


# %% a member equals the instance it was written as


def test_member_equals_an_instance_with_the_same_fields() -> None:
    """
    A member equals a plain instance with its fields, from either side.
    """
    plain = KeywordOnlySettings(width=10, label="wide")
    assert (PredefinedSettings.WIDE == plain, plain == PredefinedSettings.WIDE) == (
        True,
        True,
    )


def test_member_differs_from_another_member() -> None:
    """
    Two members written with different fields are unequal.
    """
    assert PredefinedSettings.NARROW != PredefinedSettings.WIDE


def test_member_hashes_as_the_instance_written() -> None:
    """
    A member and a plain instance with its fields are one key.
    """
    assert {PredefinedSettings.NARROW: "member"}[
        KeywordOnlySettings(width=2)
    ] == "member"


def test_member_is_found_by_an_instance_with_its_fields() -> None:
    """
    An instance read back from storage turns into the member it stands for.
    """
    assert PredefinedSettings(KeywordOnlySettings(width=2)) is PredefinedSettings.NARROW


# %% a member works where the dataclass is expected


def test_member_serves_as_a_field_default() -> None:
    """
    A dataclass whose field defaults to a member holds that member.
    """
    assert SettingsHolder().settings is PredefinedSettings.NARROW


def test_replace_on_the_value_gives_a_plain_instance() -> None:
    """
    Replacing a field on a member's value gives a plain instance with that change.
    """
    assert replace(PredefinedSettings.WIDE.value, label="changed") == (
        KeywordOnlySettings(width=10, label="changed")
    )


def test_member_survives_pickling() -> None:
    """
    A pickled member loads as the same member.
    """
    assert (
        pickle.loads(pickle.dumps(PredefinedSettings.WIDE)) is PredefinedSettings.WIDE
    )


# %% a mixed-in dataclass that is not frozen


@dataclass(kw_only=True)
class MutableSettings:
    """
    Settings whose fields can be changed after they are built.
    """

    width: int
    """
    A field that can be changed.
    """


def test_member_of_a_mutable_dataclass_hashes_by_its_name() -> None:
    """
    A member of an enumeration that mixes in an unhashable dataclass is still a key.
    """

    class PredefinedMutableSettings(MutableSettings, DataclassInstanceEnum):
        MEMBER = MutableSettings(width=1)

    assert {PredefinedMutableSettings.MEMBER: "member"}[
        PredefinedMutableSettings.MEMBER
    ] == "member"


def test_changed_member_compares_by_its_current_fields() -> None:
    """
    A member whose field was changed equals an instance with the changed field, not the
    instance it was written as.
    """

    class PredefinedMutableSettings(MutableSettings, DataclassInstanceEnum):
        MEMBER = MutableSettings(width=1)

    PredefinedMutableSettings.MEMBER.width = 5
    assert (
        PredefinedMutableSettings.MEMBER == MutableSettings(width=5),
        PredefinedMutableSettings.MEMBER == PredefinedMutableSettings.MEMBER.value,
    ) == (True, False)


# %% misuse is refused


def test_enumeration_without_dataclass_is_refused() -> None:
    """
    An enumeration that mixes in no dataclass cannot have members.
    """
    with pytest.raises(MixedInDataclassMissingError):

        class WithoutDataclass(DataclassInstanceEnum):
            MEMBER = KeywordOnlySettings(width=1)


def test_member_written_as_another_value_is_refused() -> None:
    """
    A member written as something other than an instance of the dataclass is refused.
    """
    with pytest.raises(MemberValueNotAnInstanceError):

        class WrittenAsNumber(KeywordOnlySettings, DataclassInstanceEnum):
            MEMBER = 1
