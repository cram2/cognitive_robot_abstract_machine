"""
Fields that the association classes of a class and of its subclasses declare under one
name, some substitutable for each other and some not.
"""

from __future__ import annotations

from dataclasses import dataclass

from typing_extensions import Self

from krrood.patterns.dataclass_association_with_delegation import DerivedAssociation
from krrood.patterns.role import Role

# %% materials


@dataclass(kw_only=True, eq=False)
class Material:
    """
    What something is made of.
    """


@dataclass(kw_only=True, eq=False)
class Glass(Material):
    """
    A material one can see through.
    """


# %% a subclass's association narrowing the type


@dataclass(kw_only=True, eq=False)
class Shelf:
    """
    A shelf whose features name the material it is made of.
    """


@dataclass(kw_only=True, eq=False)
class GlassShelf(Shelf):
    """
    A shelf whose features name glass as its material.
    """


@dataclass(kw_only=True, eq=False)
class ShelfFeatures(DerivedAssociation[Shelf]):
    """
    The material of a shelf.
    """

    described_shelf: Shelf
    """
    The shelf the features describe.
    """

    material: Material
    """
    What the shelf is made of.
    """

    @classmethod
    def associated_object_field_name(cls) -> str:
        return "described_shelf"

    @classmethod
    def from_instance(cls, *, instance: Shelf) -> Self:
        return cls(described_shelf=instance, material=Material())


@dataclass(kw_only=True, eq=False)
class GlassShelfFeatures(DerivedAssociation[GlassShelf]):
    """
    The material of a glass shelf.
    """

    described_shelf: GlassShelf
    """
    The shelf the features describe.
    """

    material: Glass
    """
    The glass the shelf is made of.
    """

    @classmethod
    def associated_object_field_name(cls) -> str:
        return "described_shelf"

    @classmethod
    def from_instance(cls, *, instance: GlassShelf) -> Self:
        return cls(described_shelf=instance, material=Glass())


# %% a subclass's association changing the type


@dataclass(kw_only=True, eq=False)
class Lamp:
    """
    A lamp whose features give its brightness as a number.
    """

    power: float
    """
    The power the lamp draws, in watts.
    """


@dataclass(kw_only=True, eq=False)
class DeskLamp(Lamp):
    """
    A lamp whose features give its brightness as a word.
    """


@dataclass(kw_only=True, eq=False)
class LampFeatures(DerivedAssociation[Lamp]):
    """
    The brightness of a lamp.
    """

    described_lamp: Lamp
    """
    The lamp the features describe.
    """

    brightness: float
    """
    How bright the lamp is, in lumen.
    """

    @classmethod
    def associated_object_field_name(cls) -> str:
        return "described_lamp"

    @classmethod
    def from_instance(cls, *, instance: Lamp) -> Self:
        return cls(described_lamp=instance, brightness=instance.power * 10)


@dataclass(kw_only=True, eq=False)
class DeskLampFeatures(DerivedAssociation[DeskLamp]):
    """
    The brightness of a desk lamp, in words.
    """

    described_lamp: DeskLamp
    """
    The lamp the features describe.
    """

    brightness: str
    """
    How bright the lamp is.
    """

    @classmethod
    def associated_object_field_name(cls) -> str:
        return "described_lamp"

    @classmethod
    def from_instance(cls, *, instance: DeskLamp) -> Self:
        return cls(described_lamp=instance, brightness="bright")


# %% a subclass's role declaring a field of its ancestor's derived association


@dataclass(kw_only=True, eq=False)
class Cart:
    """
    A cart whose features name its owner.
    """


@dataclass(kw_only=True, eq=False)
class ElectricCart(Cart):
    """
    A cart whose roles name its owners.
    """


@dataclass(kw_only=True, eq=False)
class CartFeatures(DerivedAssociation[Cart]):
    """
    The owner of a cart.
    """

    described_cart: Cart
    """
    The cart the features describe.
    """

    owner_name: str
    """
    The name of the one owner of the cart.
    """

    @classmethod
    def associated_object_field_name(cls) -> str:
        return "described_cart"

    @classmethod
    def from_instance(cls, *, instance: Cart) -> Self:
        return cls(described_cart=instance, owner_name="")


@dataclass(kw_only=True, eq=False)
class RentedCart(Role[ElectricCart]):
    """
    An electric cart rented to someone, which it may be several times over.
    """

    owner_name: str
    """
    The name of the one renting the cart.
    """


# %% a subclass declaring a field of its ancestor's derived association itself


@dataclass(kw_only=True, eq=False)
class Box:
    """
    A box whose features give its volume.
    """


@dataclass(kw_only=True, eq=False)
class Crate(Box):
    """
    A box that keeps its volume as a field of the same type.
    """

    volume: float
    """
    The volume of the crate, in liters.
    """


@dataclass(kw_only=True, eq=False)
class CubeBox(Box):
    """
    A box that computes its volume with a method.
    """

    edge: float
    """
    The length of each edge, in decimeters.
    """

    def volume(self) -> float:
        """
        :return: The volume of the box, in liters.
        """
        return self.edge**3


@dataclass(kw_only=True, eq=False)
class BoxFeatures(DerivedAssociation[Box]):
    """
    The volume of a box.
    """

    described_box: Box
    """
    The box the features describe.
    """

    volume: float
    """
    The volume of the box, in liters.
    """

    @classmethod
    def associated_object_field_name(cls) -> str:
        return "described_box"

    @classmethod
    def from_instance(cls, *, instance: Box) -> Self:
        return cls(described_box=instance, volume=0.0)


# %% an association declaring a field of the class itself


@dataclass(kw_only=True, eq=False)
class Bin:
    """
    A bin that keeps its capacity itself.
    """

    capacity: float
    """
    How much the bin holds, in liters.
    """


@dataclass(kw_only=True, eq=False)
class BinFeatures(DerivedAssociation[Bin]):
    """
    Features of a bin that declare its capacity again.
    """

    described_bin: Bin
    """
    The bin the features describe.
    """

    capacity: float
    """
    How much the bin holds, in liters.
    """

    @classmethod
    def associated_object_field_name(cls) -> str:
        return "described_bin"

    @classmethod
    def from_instance(cls, *, instance: Bin) -> Self:
        return cls(described_bin=instance, capacity=instance.capacity)
