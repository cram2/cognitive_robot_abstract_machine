"""
Object libraries: directories of ready-made object models, each a folder with a URDF and
its meshes, that the plan builder offers besides the meshes beside coraplex, such as a
checkout of the ``semantic_digital_twin_meshes`` repository named by
:data:`LIBRARY_VARIABLE`.

A library model is named ``<library>/<path of its URDF in the library>``, so the plan,
the builder's file route and the generated demo all resolve it the same way; a mesh
beside coraplex keeps its bare file name.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

from typing_extensions import Dict, List, Mapping, Optional

from cramera_protocol.object_library import (
    CollectionEntry,
    CollectionFile,
    CollectionKey,
    LibraryVariable,
    ObjectCollection,
)
from cramera_protocol.plan_builder import ObjectModel

LIBRARY_VARIABLE = LibraryVariable.LIBRARIES.value
"""
The environment variable naming further libraries, separated like ``PATH``.
"""

SEPARATOR = "/"
"""
Separates a library model's library from its path in the library.
"""

ID_PREFIX = re.compile(r"^\d+-")
"""
The catalogue number a model folder's name may start with, as in ``139-folding_crate``.
"""


class LibraryFile(StrEnum):
    """
    The names a library is read by.
    """

    OBJECTS = "objects"
    """
    The directory holding the models, below the library's root.
    """

    MODEL = "model.urdf"
    """
    A model's description, in its own folder.
    """

    COLLECTION = CollectionFile.COLLECTION.value
    """
    The names of a collection's models, by the slug of their folders, read by
    :class:`~cramera_protocol.object_library.ObjectCollection`.
    """


class ObjectGrasp(StrEnum):
    """
    How the robot takes hold of a library model.
    """

    ANY_SIDE = "any_side"
    """
    Around the model's origin, from any side, as nothing more is known of its shape.
    """

    FROM_ABOVE = "from_above"
    """
    From straight above, around the middle of its collision geometry, as a small block
    standing on a table is taken.
    """


# %% library


@dataclass(frozen=True)
class ListedModel:
    """
    A model's entry in its collection, with the group the collection puts it in.
    """

    entry: CollectionEntry
    """
    The model's entry.
    """

    group: str
    """
    The title of the entry's category; the collection's folder as words for an entry
    of no category.
    """


@dataclass(frozen=True)
class ObjectLibrary:
    """
    One directory of object models.
    """

    directory: Path
    """
    The library's root, holding its ``objects`` directory.
    """

    @property
    def name(self) -> str:
        """
        :return: The name a model identifier starts with.
        """
        return self.directory.name

    def is_library(self) -> bool:
        """
        :return: Whether the directory holds models.
        """
        return (self.directory / LibraryFile.OBJECTS).is_dir()

    def models(self) -> List[ObjectModel]:
        """
        :return: Every model of the library, sorted by identifier.
        """
        descriptions = sorted(
            (self.directory / LibraryFile.OBJECTS).rglob(LibraryFile.MODEL)
        )
        listed = self.listed_models()
        models: List[ObjectModel] = []
        for description in descriptions:
            identifier = SEPARATOR.join(
                (self.name, description.relative_to(self.directory).as_posix())
            )
            found = listed.get(self.slug(description))
            if found is None:
                models.append(
                    ObjectModel(identifier=identifier, name=self.readable(description))
                )
                continue
            models.append(
                ObjectModel(
                    identifier=identifier,
                    name=found.entry.name,
                    description=found.entry.description,
                    group=found.group,
                    container=True if found.entry.is_container() else None,
                )
            )
        return models

    def listed_models(self) -> Dict[str, ListedModel]:
        """
        :return: The entry of every model the library's collection files name, with
            its group, by slug.
        """
        listed: Dict[str, ListedModel] = {}
        for path in sorted(
            (self.directory / LibraryFile.OBJECTS).rglob(LibraryFile.COLLECTION)
        ):
            collection = ObjectCollection.from_file(path)
            folder = self.words(path.parent.name)
            for entry in collection.entries:
                group = folder
                if entry.category is not None:
                    group = collection.category_title(entry.category) or self.words(
                        entry.category
                    )
                listed[entry.slug] = ListedModel(entry=entry, group=group)
        return listed

    def entry_values(self, key: CollectionKey) -> Dict[str, str]:
        """
        :param key: A key of a collection's model entries.
        :return: The value the library's collection files give under the key, by slug,
            for the models whose entry gives one.
        """
        return {
            entry[CollectionKey.SLUG]: entry[key]
            for entry in self.collection_entries()
            if key in entry
        }

    def collection_entries(self) -> List[Dict[str, str]]:
        """
        :return: The model entries of every collection file of the library.
        """
        entries: List[Dict[str, str]] = []
        for collection in sorted(
            (self.directory / LibraryFile.OBJECTS).rglob(LibraryFile.COLLECTION)
        ):
            entries.extend(
                entry.to_json()
                for entry in ObjectCollection.from_file(collection).entries
            )
        return entries

    @staticmethod
    def slug(description: Path) -> str:
        """
        :param description: A model's URDF.
        :return: Its folder's name without the catalogue number.
        """
        return ID_PREFIX.sub("", description.parent.name)

    @classmethod
    def readable(cls, description: Path) -> str:
        """
        :param description: A model's URDF.
        :return: Its folder's slug as words, for a model no collection names.
        """
        return cls.words(cls.slug(description))

    @staticmethod
    def words(slug: str) -> str:
        """
        :param slug: A folder's or a category's slug, such as ``storage-shelving``.
        :return: The slug as capitalised words, such as ``Storage shelving``.
        """
        return slug.replace("_", " ").replace("-", " ").capitalize()


# %% libraries


@dataclass(frozen=True)
class DescribedModel:
    """
    An object model with what its library's collection says about it.
    """

    model: ObjectModel
    """
    The model.
    """

    color: Optional[str]
    """
    The name perception gives the model's color, see :meth:`ObjectLibraries.color_of`.
    """

    grasp: ObjectGrasp
    """
    How the model is taken hold of, see :meth:`ObjectLibraries.grasp_of`.
    """


@dataclass(frozen=True)
class ObjectLibraries:
    """
    Every library the builder offers.
    """

    libraries: List[ObjectLibrary] = field(default_factory=list)
    """
    The libraries, in the order their models are listed.
    """

    @classmethod
    def of_environment(
        cls,
        environment: Optional[Mapping[str, str]] = None,
        resources: Optional[Path] = None,
    ) -> ObjectLibraries:
        """
        :param environment: The environment variables, the process's by default.
        :param resources: A directory whose children may be libraries, if any.
        :return: The libraries of :data:`LIBRARY_VARIABLE`, then those in ``resources``;
            a directory that holds no models is left out, and a name is offered once.
        """
        environment = os.environ if environment is None else environment
        named = [
            Path(entry)
            for entry in environment.get(LIBRARY_VARIABLE, "").split(os.pathsep)
            if entry
        ]
        found = (
            sorted(resources.iterdir())
            if resources is not None and resources.is_dir()
            else []
        )
        libraries: Dict[str, ObjectLibrary] = {}
        for directory in named + found:
            library = ObjectLibrary(directory.resolve())
            if library.is_library() and library.name not in libraries:
                libraries[library.name] = library
        return cls(list(libraries.values()))

    def models(self) -> List[ObjectModel]:
        """
        :return: The models of every library, library by library.
        """
        return [model for library in self.libraries for model in library.models()]

    def described_models(self) -> List[DescribedModel]:
        """
        Reads each library's collections once, where asking :meth:`color_of` and
        :meth:`grasp_of` for every model reads them once per model.

        :return: The models of every library, as :meth:`models` lists them, each with
            its color and grasp.
        """
        described: List[DescribedModel] = []
        for library in self.libraries:
            colors = library.entry_values(CollectionKey.COLOR)
            grasps = library.entry_values(CollectionKey.GRASP)
            for model in library.models():
                _, _, relative = model.identifier.partition(SEPARATOR)
                slug = ObjectLibrary.slug(Path(relative))
                grasp = grasps.get(slug)
                described.append(
                    DescribedModel(
                        model=model,
                        color=colors.get(slug),
                        grasp=(
                            ObjectGrasp.ANY_SIDE
                            if grasp is None
                            else ObjectGrasp(grasp)
                        ),
                    )
                )
        return described

    def roots(self) -> Dict[str, Path]:
        """
        :return: Each library's root by its name.
        """
        return {library.name: library.directory for library in self.libraries}

    def grasp_of(self, identifier: str) -> ObjectGrasp:
        """
        :param identifier: An object model's identifier.
        :return: How the model is taken hold of: as its library's collection says, else
            from any side.
        """
        grasp = self.entry_value(identifier, CollectionKey.GRASP)
        return ObjectGrasp.ANY_SIDE if grasp is None else ObjectGrasp(grasp)

    def contributed_annotation(self, *, model: str) -> str | None:
        """
        :param model: An object model's identifier.
        :return: The registry identifier of the annotation the model's objects carry,
            as its library's collection names it, or None when it names none.
        """
        return self.entry_value(model, CollectionKey.ANNOTATION)

    def entry_of(self, identifier: str) -> Optional[CollectionEntry]:
        """
        :param identifier: An object model's identifier.
        :return: The model's entry in its library's collection, or None for a model no
            library entry describes.
        """
        library, _, relative = identifier.partition(SEPARATOR)
        for candidate in self.libraries:
            if relative and candidate.name == library:
                listed = candidate.listed_models().get(
                    ObjectLibrary.slug(Path(relative))
                )
                return None if listed is None else listed.entry
        return None

    def grasp_frame_of(self, identifier: str) -> Optional[str]:
        """
        :param identifier: An object model's identifier.
        :return: The link of the model's description a gripper holds it at, as its
            library's collection names it, or None for a model of none.
        """
        entry = self.entry_of(identifier)
        return None if entry is None else entry.grasp_frame()

    def is_container(self, identifier: str) -> bool:
        """
        :param identifier: An object model's identifier.
        :return: Whether its library's collection says the model holds things put into
            it from above.
        """
        entry = self.entry_of(identifier)
        return entry is not None and entry.is_container()

    def color_of(self, identifier: str) -> Optional[str]:
        """
        :param identifier: An object model's identifier.
        :return: The name perception gives the model's color, as its library's
            collection says, or None when it says none.
        """
        return self.entry_value(identifier, CollectionKey.COLOR)

    def entry_value(self, identifier: str, key: CollectionKey) -> Optional[str]:
        """
        :param identifier: An object model's identifier.
        :param key: A key of a collection's model entries.
        :return: The value the model's entry in its library's collection gives under the
            key, or None for a model no library entry gives one.
        """
        library, _, relative = identifier.partition(SEPARATOR)
        for candidate in self.libraries:
            if relative and candidate.name == library:
                return candidate.entry_values(key).get(
                    ObjectLibrary.slug(Path(relative))
                )
        return None

    def path_of(self, identifier: str, directory: Optional[Path]) -> Optional[Path]:
        """
        :param identifier: An object model's identifier.
        :param directory: The directory of the models no library holds, None where it
            is not installed.
        :return: The model's file; None for a model no library holds where that
            directory is not installed.
        """
        library, _, relative = identifier.partition(SEPARATOR)
        roots = self.roots()
        if relative and library in roots:
            return roots[library] / relative
        return None if directory is None else directory / identifier
