"""
The object annotations installed packages contribute through the identifier registry,
which the objects of a library model carry when its collection names one.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from typing_extensions import FrozenSet, Type

from cramera.cram_imports import CramImports
from cramera_bridge.exceptions import UnknownWorkspaceClass
from cramera_bridge.names import class_path, missing_namespace
from cramera_protocol.registry import IdKind, Registry
from krrood.utils import recursive_subclasses
from semantic_digital_twin.semantic_annotations.mixins import HasRootBody


@dataclass(frozen=True)
class ContributedAnnotations:
    """
    The object annotations the identifier registry declares.
    """

    registry: Registry = field(default_factory=Registry.installed)
    """
    The identifier registry, the installed packages' by default.
    """

    def class_paths(self) -> FrozenSet[str]:
        """
        :return: The dotted path of every declared annotation class, read without
            importing it.
        """
        return frozenset(
            entry.path for entry in self.registry.entries(IdKind.ANNOTATION)
        )

    def named(self, name: str) -> Type[HasRootBody]:
        """
        :param name: An annotation's registry identifier, such as ``example.canister``.
        :return: Its class, once its module is imported.
        :raises UnknownWorkspaceClass: When no installed package declares the name, or
            its module defines no annotation of the declared class.
        """
        entry = self.registry.find(IdKind.ANNOTATION, name)
        if entry is None:
            raise UnknownWorkspaceClass(
                name,
                sorted(
                    str(each.identifier)
                    for each in self.registry.entries(IdKind.ANNOTATION)
                ),
                missing_namespace(IdKind.ANNOTATION, name),
            )
        CramImports().module(entry.module)
        for candidate in recursive_subclasses(HasRootBody):
            if class_path(candidate) == entry.path:
                return candidate
        raise UnknownWorkspaceClass(name, [entry.path])
