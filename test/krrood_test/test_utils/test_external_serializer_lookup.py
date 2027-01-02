"""
Tests that the serializer of a class is searched for once, until another serializer is
defined.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from krrood.adapters.json_serializer import (
    DataclassJSONSerializer,
    ExternalClassJSONSerializer,
    JSONSerializableTypeRegistry,
)

# %% remembering the serializer of a class


@dataclass(kw_only=True)
class Pair:
    """
    A dataclass that no serializer is registered for by itself.
    """

    first: int
    """
    The first number.
    """


def test_looking_up_the_serializer_of_a_class_again_does_not_search_again(
    monkeypatch: pytest.MonkeyPatch,
):
    """
    The second lookup asks no serializer whether it suits the class.
    """
    registry = JSONSerializableTypeRegistry()
    registry.get_external_serializer(clazz=Pair)
    questions = []
    monkeypatch.setattr(
        DataclassJSONSerializer,
        "matches_generic_type",
        classmethod(lambda cls, *, clazz: questions.append(clazz) or True),
    )

    serializer = registry.get_external_serializer(clazz=Pair)

    assert (serializer, questions) == (DataclassJSONSerializer, [])


def test_a_serializer_defined_after_a_lookup_is_found():
    """
    A serializer for exactly the class replaces the more general one found before.
    """

    @dataclass(kw_only=True)
    class LatePair(Pair):
        """
        A dataclass whose own serializer is defined after its first lookup.
        """

    registry = JSONSerializableTypeRegistry()
    assert registry.get_external_serializer(clazz=LatePair) is DataclassJSONSerializer

    @dataclass(kw_only=True)
    class LatePairJSONSerializer(ExternalClassJSONSerializer[LatePair]):
        """
        The serializer of the late pair.
        """

    assert registry.get_external_serializer(clazz=LatePair) is LatePairJSONSerializer
