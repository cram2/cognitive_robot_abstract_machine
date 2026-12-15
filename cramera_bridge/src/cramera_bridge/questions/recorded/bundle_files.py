"""Where the engine finds the files of a recorded bundle."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

from typing_extensions import List

from cramera_bridge.questions.exceptions import (
    BundleFileMissing,
    BundleFileOutsideBundle,
    UnknownBundle,
)
from cramera_bridge.questions.recorded.documents import BundleFileName

# %% files


class BundleFiles(ABC):
    """The recorded bundles of a scenes store, each a directory of files."""

    @abstractmethod
    def file(self, *, bundle: str, relative: str) -> Path:
        """
        :param bundle: A bundle name.
        :param relative: A file of the bundle, relative to the bundle directory.
        :return: The file.
        :raises UnknownBundle: When the store holds no such bundle.
        :raises BundleFileOutsideBundle: When the path leaves the bundle.
        :raises BundleFileMissing: When the bundle has no such file.
        """

    @abstractmethod
    def bundle_names(self) -> List[str]:
        """
        :return: The names of the bundles the store holds, in name order.
        """


@dataclass(frozen=True, kw_only=True)
class DirectoryBundleFiles(BundleFiles):
    """The bundles in the subdirectories of one directory."""

    root: Path
    """The directory holding one subdirectory per bundle."""

    def file(self, *, bundle: str, relative: str) -> Path:
        directory = (self.root / bundle).resolve()
        if (
            directory.parent != self.root.resolve()
            or not (directory / BundleFileName.SCENE).is_file()
        ):
            raise UnknownBundle(name=bundle)
        path = (directory / relative).resolve()
        if not path.is_relative_to(directory):
            raise BundleFileOutsideBundle(bundle=bundle, relative=relative)
        if not path.is_file():
            raise BundleFileMissing(bundle=bundle, relative=relative)
        return path

    def bundle_names(self) -> List[str]:
        return sorted(
            child.name
            for child in self.root.iterdir()
            if (child / BundleFileName.SCENE).is_file()
        )
