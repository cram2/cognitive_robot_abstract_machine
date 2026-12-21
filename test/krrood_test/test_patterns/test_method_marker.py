"""
Markers that register the method they mark once the class that defines it is named.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from typing_extensions import Callable

from krrood.patterns.method_marker import MethodMarker

# %% a marker that records its registrations


@dataclass(kw_only=True)
class RecordingMarker(MethodMarker):
    """
    Records the class and name it is registered under.
    """

    method: Callable
    """
    The marked method.
    """

    registrations: list[tuple[type, str]] = field(default_factory=list)
    """
    The classes and names the method was registered under, in order.
    """

    def register_marked_method(self, *, owner: type, name: str) -> None:
        self.registrations.append((owner, name))


# %% registration


def test_a_marker_registers_its_method_under_the_class_and_name_that_define_it():
    marker = RecordingMarker(method=lambda self: 1)

    class Owner:
        marked = marker

    assert marker.registrations == [(Owner, "marked")]


def test_a_marker_outside_a_class_body_is_not_registered():
    marker = RecordingMarker(method=lambda self: 1)
    assert marker.registrations == []
