"""
Roles of a class and of its subclass declaring one field with narrower types, once
through a type parameter of a generic role and once by redeclaring it.
"""

from __future__ import annotations

from dataclasses import dataclass

from typing_extensions import Generic, TypeVar

from krrood.patterns.role import Role

from .overridden_association_fields import Glass, Material

# %% role takers


@dataclass(kw_only=True, eq=False)
class Vessel:
    """
    Something that holds liquids.
    """


@dataclass(kw_only=True, eq=False)
class Barrel(Vessel):
    """
    A vessel whose covers may be of any material.
    """


@dataclass(kw_only=True, eq=False)
class GlassBarrel(Barrel):
    """
    A barrel whose covers are of glass.
    """


@dataclass(kw_only=True, eq=False)
class Pallet:
    """
    A platform goods are stacked on.
    """


@dataclass(kw_only=True, eq=False)
class WoodenPallet(Pallet):
    """
    A pallet made of wood.
    """


# %% narrowing through a type parameter

TVessel = TypeVar("TVessel", bound=Vessel)
"""
The vessel a cover is put on.
"""

TCover = TypeVar("TCover", bound=Material)
"""
The material of a cover.
"""


@dataclass(kw_only=True, eq=False)
class CoveredVessel(Role[TVessel], Generic[TVessel, TCover]):
    """
    A vessel with a cover, whose material each kind of vessel binds.
    """

    cover: TCover
    """
    The material of the cover.
    """


@dataclass(kw_only=True, eq=False)
class CoveredBarrel(CoveredVessel[Barrel, Material]):
    """
    A barrel with a cover of any material.
    """


@dataclass(kw_only=True, eq=False)
class CoveredGlassBarrel(CoveredVessel[GlassBarrel, Glass]):
    """
    A glass barrel with a cover of glass.
    """


# %% narrowing by redeclaring the field


@dataclass(kw_only=True, eq=False)
class LoadedPallet(Role[Pallet]):
    """
    A pallet carrying a load of any material.
    """

    load: Material
    """
    The material of the load.
    """


@dataclass(kw_only=True, eq=False)
class LoadedWoodenPallet(Role[WoodenPallet]):
    """
    A wooden pallet carrying a load of glass, declared again with the narrower type.
    """

    load: Glass
    """
    The glass the pallet carries.
    """
