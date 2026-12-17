"""
A family of derived associations, summaries of animals and plants, in which one plant
class has two summaries.
"""

from __future__ import annotations

from abc import ABC
from dataclasses import dataclass

from typing_extensions import Self

from krrood.class_diagrams.utils import T
from krrood.patterns.dataclass_association_with_delegation import DerivedAssociation

# %% what is summarized


@dataclass(kw_only=True, eq=False)
class Animal:
    """
    An animal with a name.
    """

    name: str
    """
    What the animal is called.
    """


@dataclass(kw_only=True, eq=False)
class Dog(Animal):
    """
    An animal that barks.
    """


@dataclass(kw_only=True, eq=False)
class Puppy(Dog):
    """
    A young dog, which has no summary of its own.
    """


@dataclass(kw_only=True, eq=False)
class Plant:
    """
    A plant, which two summaries claim.
    """


# %% the summaries


@dataclass(kw_only=True, eq=False)
class Summary(DerivedAssociation[T], ABC):
    """
    The family of summaries, each of one class of objects.
    """

    summarized: T
    """
    The object the summary describes.
    """

    @classmethod
    def associated_object_field_name(cls) -> str:
        return "summarized"


@dataclass(kw_only=True, eq=False)
class AnimalSummary(Summary[Animal]):
    """
    An animal summarized by the length of its name.
    """

    name_length: int
    """
    How many letters the animal's name has.
    """

    @classmethod
    def from_instance(cls, *, instance: Animal) -> Self:
        return cls(summarized=instance, name_length=len(instance.name))


@dataclass(kw_only=True, eq=False)
class DogSummary(Summary[Dog]):
    """
    A dog summarized as a dog.
    """

    @classmethod
    def from_instance(cls, *, instance: Dog) -> Self:
        return cls(summarized=instance)


@dataclass(kw_only=True, eq=False)
class PlantSummary(Summary[Plant]):
    """
    One summary of a plant.
    """

    @classmethod
    def from_instance(cls, *, instance: Plant) -> Self:
        return cls(summarized=instance)


@dataclass(kw_only=True, eq=False)
class OtherPlantSummary(Summary[Plant]):
    """
    Another summary of a plant, which the family does not allow.
    """

    @classmethod
    def from_instance(cls, *, instance: Plant) -> Self:
        return cls(summarized=instance)
