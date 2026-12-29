"""
Decorators that mark a method of a class and register it once the class is created.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

# %% method marker


@dataclass(kw_only=True)
class MethodMarker(ABC):
    """
    What a decorator puts in place of the method it marks, so the method is registered
    with the class that defines it, under its name, when Python creates that class.
    """

    @abstractmethod
    def register_marked_method(self, *, owner: type, name: str) -> None:
        """
        Register the marked method.

        :param owner: The class that defines the method.
        :param name: The name the method is defined under.
        """

    def __set_name__(self, owner: type, name: str) -> None:
        """
        Register the marked method once the class that defines it is created.
        """
        self.register_marked_method(owner=owner, name=name)
