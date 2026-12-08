"""
A base class that annotates an attribute as a contract, and a dataclass that computes it
as a property from a field of its own, as probabilistic models do with their variables.
"""

from __future__ import annotations

from abc import ABC
from dataclasses import dataclass, field

# %% contract and its computed implementation


class MembersContract(ABC):
    """
    A contract that every implementation has members, either stored or computed.
    """

    members: tuple[int, ...]
    """
    The members, in ascending order.
    """


@dataclass(kw_only=True)
class MembersComputedFromStoredSets(MembersContract):
    """
    An implementation that computes its members from the sets of joined and departed
    members it stores.
    """

    joined_members: set[int] = field(default_factory=set)
    """
    Every member that ever joined, in no order.
    """

    departed_members: set[int] = field(default_factory=set)
    """
    The joined members that departed again, in no order.
    """

    @property
    def members(self) -> tuple[int, ...]:
        return tuple(sorted(self.joined_members - self.departed_members))
