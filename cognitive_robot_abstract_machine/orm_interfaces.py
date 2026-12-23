"""
The ORM interfaces the packages of this repository generate with ORMatic.

The interfaces are generated rather than written, so the repository ignores them instead
of tracking them: a fresh checkout carries no database mapping at all, and nothing can
be persisted or turned into a data access object until they have been generated once.
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from dataclasses import dataclass, field
from functools import cached_property
from enum import StrEnum
from pathlib import Path

from tqdm import tqdm
from typing_extensions import Sequence

from cognitive_robot_abstract_machine import orm_generation
from cognitive_robot_abstract_machine.exceptions import (
    OrmGenerationFailedError,
    MissingORMGeneratorError,
    UnknownOrmPackageError,
    UnorderableOrmInterfacesError,
)
from krrood.source_analysis.import_scope import module_level_imports
from krrood.class_diagrams.progress_report import (
    ClassDiagramProgress,
    ProgressEnvironmentVariable,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
"""
Root of the checkout this package is installed from.
"""

INTERFACE_FILE_NAME = "ormatic_interface.py"
"""
Name every package's generator writes its interface to.
"""


class ObjectRelationalMappingScriptFileName(StrEnum):
    """
    The names of the scripts every package with an ORM interface keeps in its
    ``scripts`` folder.
    """

    GENERATOR = "generate_orm.py"
    """
    The script generating the package's interface, whose module-level imports of other
    interfaces declare the interfaces it builds on.
    """


SOURCE_FILE_PATTERN = "*.py"
"""
What a module of a package is named like.
"""

MAPPING_ENGINE_SOURCE_FOLDERS: tuple[Path, ...] = (
    Path("krrood"),
    Path("cognitive_robot_abstract_machine"),
)
"""
Folders of a checkout that every generator reads whichever package it is building for,
relative to the root: the library that maps the classes, and the module that runs the
generators.
"""

PROGRESS_DESCRIPTION = "Building ORM interfaces"
"""
What the progress bar of a build calls itself.
"""

PROGRESS_REQUESTED = "1"
"""
What a generator is told to report the classes it finishes.
"""

# %% what a build shows while it runs


@dataclass(kw_only=True)
class BuildProgress:
    """
    A bar counting the classes of the interface being built, and how many of the
    interfaces are done.
    """

    total_interfaces: int
    """
    How many interfaces the build covers.
    """

    show_generator_output: bool
    """
    Whether the generators write to the terminal, which leaves no room for a bar.
    """

    completed_interfaces: int = field(default=0, init=False)
    """
    How many of them are built.
    """

    bar: tqdm | None = field(default=None, init=False)
    """
    The bar, absent while the generators have the terminal to themselves.
    """

    counted_classes: bool = field(default=False, init=False)
    """
    Whether the interface being built has said how many classes it holds.
    """

    def __enter__(self) -> BuildProgress:
        if not self.show_generator_output:
            self.bar = tqdm(unit="class")
            self.show_interfaces_done()
        return self

    def __exit__(self, *exception: object) -> None:
        if self.bar is not None:
            self.bar.close()

    def show_interfaces_done(self) -> None:
        """
        Put how far along the interfaces are beside the bar.
        """
        self.bar.set_description_str(
            f"{PROGRESS_DESCRIPTION} {self.completed_interfaces}/{self.total_interfaces}"
        )

    def start(self, *, package_name: str) -> None:
        """
        Begin reporting on the interface of a package.

        :param package_name: The package whose interface is being built.
        """
        self.counted_classes = False
        if self.bar is None:
            return
        self.bar.set_postfix_str(package_name)

    def advance(self, *, report: ClassDiagramProgress) -> None:
        """
        Count one class of the interface being built as done.

        :param report: What the generator said about the class it finished.
        """
        if self.bar is None:
            return
        if not self.counted_classes:
            self.bar.reset(total=report.total_classes)
            self.counted_classes = True
            self.show_interfaces_done()
        self.bar.update(1)

    def finish(self) -> None:
        """
        Count the interface being built as done.
        """
        self.completed_interfaces += 1
        if self.bar is None:
            return
        self.show_interfaces_done()


# %% a single package's interface


@dataclass(kw_only=True)
class ObjectRelationalMappingInterface:
    """
    The ORM interface a single package generates.
    """

    package_name: str
    """
    Dotted name of the package's module, whose folder below ``src`` holds its modules.
    """

    repository_root: Path
    """
    Root of the checkout the package lives in.
    """

    further_source_folders: tuple[Path, ...] = ()
    """
    Source folders of other packages, relative to :attr:`repository_root`, whose modules
    this interface also maps.
    """

    member_directory: Path | None = None
    """
    Directory of the workspace member shipping the package, relative to
    :attr:`repository_root`; a folder named like the package if none is given.
    """

    @property
    def directory(self) -> Path:
        """
        The directory of the workspace member shipping the package.
        """
        return self.repository_root / (self.member_directory or self.package_name)

    @cached_property
    def dependencies(self) -> tuple[str, ...]:
        """
        :return: The names of the packages whose generated interface this interface's
            generator imports with a module-level ``import`` statement, and so builds on.
        """
        tree = ast.parse(self.generator.read_text(encoding="utf-8"))
        imported_modules = [
            alias.name
            for statement in module_level_imports(tree)
            if isinstance(statement, ast.Import)
            for alias in statement.names
        ]
        interface_module_suffix = f".orm.{Path(INTERFACE_FILE_NAME).stem}"
        imported_interface_packages = [
            module.removesuffix(interface_module_suffix)
            for module in imported_modules
            if module.endswith(interface_module_suffix)
        ]
        return tuple(
            dict.fromkeys(
                package_name
                for package_name in imported_interface_packages
                if package_name != self.package_name
            )
        )

    @property
    def generator(self) -> Path:
        """
        The script that generates this interface.
        """
        return (
            self.directory / "scripts" / ObjectRelationalMappingScriptFileName.GENERATOR
        )

    @property
    def path(self) -> Path:
        """
        The generated interface file.
        """
        return self.sources / "orm" / INTERFACE_FILE_NAME

    @property
    def sources(self) -> Path:
        """
        The source folder holding the modules this interface maps.
        """
        return self.directory.joinpath("src", *self.package_name.split("."))

    @property
    def further_sources(self) -> list[Path]:
        """
        The source folders of other packages whose modules this interface also maps.
        """
        return [self.repository_root / folder for folder in self.further_source_folders]

    @property
    def mapping_engine_sources(self) -> list[Path]:
        """
        The folders of the library that maps this package's classes and of the module
        that runs its generator.
        """
        return [
            self.repository_root / folder for folder in MAPPING_ENGINE_SOURCE_FOLDERS
        ]

    @property
    def inputs(self) -> list[Path]:
        """
        The files this package contributes to a build: its generator, the modules of its
        source folder and of its further source folders, and those of the mapping engine.

        The interface itself is written by a build rather than read by one, so it is not
        among them.
        """
        modules = [
            module
            for source_folder in (
                self.sources,
                *self.further_sources,
                *self.mapping_engine_sources,
            )
            for module in source_folder.rglob(SOURCE_FILE_PATTERN)
            if module != self.path
        ]
        return [self.generator, *modules]

    @property
    def is_outdated(self) -> bool:
        """
        Whether this interface is missing, or older than a file this package contributes
        to a build.

        ..note:: A checkout that cannot build the interface counts as outdated, so the
            build runs and reports what it is missing rather than being skipped.
        """
        if not self.path.exists() or not self.generator.exists():
            return True
        generated_at = self.path.stat().st_mtime
        return any(source.stat().st_mtime > generated_at for source in self.inputs)

    def remove(self) -> None:
        """
        Delete the interface, so that a stale version cannot be imported while the new
        one is generated.
        """
        self.path.unlink(missing_ok=True)

    def require_generator(self) -> None:
        """
        Make sure the package still has the script that generates its interface.

        :raises MissingOrmGeneratorError: If the package has no generator.
        """
        if not self.generator.exists():
            raise MissingORMGeneratorError(
                package_name=self.package_name, path=self.generator
            )


# %% reading a run's output back


@dataclass(kw_only=True)
class GenerationOutput:
    """
    What a generation run writes, read back one line at a time.
    """

    progress: BuildProgress
    """
    What the classes and interfaces the run finishes are reported to.
    """

    package_name: str | None = field(default=None, init=False)
    """
    The package whose generator is running, absent until the run names one.
    """

    written: list[str] = field(default_factory=list, init=False)
    """
    The lines carrying no report, kept for a failure to quote.
    """

    def read(self, *, line: str) -> None:
        """
        Take in one line of the run's output.

        :param line: The line, as the run wrote it.
        """
        started = orm_generation.GeneratorStarted.from_line(line=line)
        if started is not None:
            self.start(package_name=started.package_name)
            return
        report = ClassDiagramProgress.from_line(line=line)
        if report is None:
            self.written.append(line)
            return
        self.progress.advance(report=report)

    def start(self, *, package_name: str) -> None:
        """
        Begin reading the output of a package's generator.

        :param package_name: The package the run has moved on to.
        """
        if self.package_name is not None:
            self.progress.finish()
        self.package_name = package_name
        self.progress.start(package_name=package_name)

    def finish(self) -> None:
        """
        Count the interface being generated as done.
        """
        if self.package_name is None:
            return
        self.progress.finish()


# %% every interface of the repository


@dataclass(kw_only=True)
class WorkspaceObjectRelationalMappingInterfaces:
    """
    The ORM interfaces of a checkout, as one unit.
    """

    interfaces: Sequence[ObjectRelationalMappingInterface]
    """
    The interfaces, in any order.
    """

    @cached_property
    def interfaces_in_build_order(self) -> tuple[ObjectRelationalMappingInterface, ...]:
        """
        :return: The interfaces, each after every interface it builds on, and otherwise
            in the order of :attr:`interfaces`.
        :raises UnorderableOrmInterfacesError: If no such order exists.
        """
        ordered: list[ObjectRelationalMappingInterface] = []
        placed_package_names: set[str] = set()
        remaining = list(self.interfaces)
        while remaining:
            buildable = next(
                (
                    interface
                    for interface in remaining
                    if set(interface.dependencies) <= placed_package_names
                ),
                None,
            )
            if buildable is None:
                raise UnorderableOrmInterfacesError(
                    package_names=tuple(
                        interface.package_name for interface in remaining
                    )
                )
            ordered.append(buildable)
            placed_package_names.add(buildable.package_name)
            remaining.remove(buildable)
        return tuple(ordered)

    def interfaces_needed_by_package(
        self, *, package_name: str
    ) -> WorkspaceObjectRelationalMappingInterfaces:
        """
        :param package_name: The package whose ORM model is read.
        :return: The package's interface and every interface it builds on.
        :raises UnknownOrmPackageError: If no interface belongs to the package.
        """
        interfaces_by_package = {
            interface.package_name: interface for interface in self.interfaces
        }
        if package_name not in interfaces_by_package:
            raise UnknownOrmPackageError(
                package_name=package_name,
                known_package_names=tuple(interfaces_by_package),
            )
        needed_package_names = set()
        unvisited_package_names = [package_name]
        while unvisited_package_names:
            visited = unvisited_package_names.pop()
            needed_package_names.add(visited)
            unvisited_package_names.extend(interfaces_by_package[visited].dependencies)
        return WorkspaceObjectRelationalMappingInterfaces(
            interfaces=tuple(
                interface
                for interface in self.interfaces
                if interface.package_name in needed_package_names
            )
        )

    @property
    def is_outdated(self) -> bool:
        """
        Whether any interface is missing, or older than a file of the checkout a build
        reads.

        ..note:: A build covers every interface at once, so a package whose ORM model
            another builds on outdates the whole workspace through its own interface,
            and no interface has to look past its own package.
        """
        return any(interface.is_outdated for interface in self.interfaces)

    def regenerate(self, *, show_generator_output: bool = False) -> None:
        """
        Build every interface anew, from an empty state and in dependency order.

        ..note:: This takes about a minute, since every package's generator introspects
            its whole class hierarchy.

        :param show_generator_output: Whether to let the generators write to the
            terminal. Their logging and the progress bar cannot share it, so asking for
            one leaves out the other.
        """
        for interface in self.interfaces:
            interface.remove()
        for interface in self.interfaces:
            interface.require_generator()

        with BuildProgress(
            total_interfaces=len(self.interfaces),
            show_generator_output=show_generator_output,
        ) as progress:
            if show_generator_output:
                self.run_writing_to_the_terminal()
                return
            self.run_reporting_to(progress=progress)

    @property
    def command(self) -> list[str]:
        """
        The command that runs every generator in one interpreter.

        ..note:: ``-P`` keeps the working directory off :data:`sys.path`, where the
            source folder of a package would shadow the installed one.
        """
        return [
            sys.executable,
            "-P",
            "-m",
            orm_generation.__name__,
            *(str(interface.generator) for interface in self.interfaces_in_build_order),
        ]

    def run_writing_to_the_terminal(self) -> None:
        """
        Run the generators with the terminal, so their logging can be read as it
        happens.

        :raises OrmGenerationFailedError: If a generator exits without having built its
            interface.
        """
        if subprocess.run(self.command).returncode != 0:
            raise OrmGenerationFailedError(
                package_name=self.unbuilt_package_name, output=""
            )

    def run_reporting_to(self, *, progress: BuildProgress) -> None:
        """
        Run the generators, counting the classes they report and keeping the rest of
        what they write for a failure to report.

        A generator logs its way through a whole class hierarchy, which would bury the
        bar, so its logging is held back rather than shown.

        :param progress: What to report the classes and interfaces they finish to.
        :raises OrmGenerationFailedError: If a generator exits without having built its
            interface.
        """
        generation = subprocess.Popen(
            self.command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env={
                **os.environ,
                ProgressEnvironmentVariable.REPORT_PROGRESS: PROGRESS_REQUESTED,
            },
        )
        output = GenerationOutput(progress=progress)
        for line in generation.stdout:
            output.read(line=line)
        if generation.wait() != 0:
            raise OrmGenerationFailedError(
                package_name=self.unbuilt_package_name, output="".join(output.written)
            )
        output.finish()

    @property
    def unbuilt_package_name(self) -> str:
        """
        The package whose interface a failed build left unwritten.

        A generator writes its interface last, so the first one missing is the one that
        gave up.
        """
        for interface in self.interfaces_in_build_order:
            if not interface.path.exists():
                return interface.package_name
        return self.interfaces_in_build_order[-1].package_name


# %% the packages of this repository that generate an ORM interface


class ObjectRelationalMappingPackage(StrEnum):
    """
    The packages of this repository that generate an ORM interface.
    """

    PROBABILISTIC_MODELS = "krrood.probabilistic_models"
    """
    Its interface builds on no other one.
    """

    SEMANTIC_DIGITAL_TWIN = "semantic_digital_twin"
    """
    Its interface builds on :attr:`PROBABILISTIC_MODELS`'s.
    """

    SEGMIND = "segmind"
    """
    Its interface builds on :attr:`CRAMPH`'s.
    """

    CRAMPH = "cramph"
    """
    Its interface builds on :attr:`SEMANTIC_DIGITAL_TWIN`'s.
    """

    GISKARDPY = "giskardpy"
    """
    Its interface builds on :attr:`CRAMPH`'s.
    """

    CORAPLEX = "coraplex"
    """
    Its interface builds on :attr:`GISKARDPY`'s.
    """

    EXPERIMENTS = "experiments"
    """
    Its interface builds on :attr:`CORAPLEX`'s.
    """

    ROBOKUDO = "robokudo"
    """
    Its interface builds on no other one.
    """


WORKSPACE_ORM_INTERFACES = WorkspaceObjectRelationalMappingInterfaces(
    interfaces=(
        ObjectRelationalMappingInterface(
            package_name=ObjectRelationalMappingPackage.PROBABILISTIC_MODELS,
            repository_root=REPOSITORY_ROOT,
            member_directory=Path("krrood", "krrood-probabilistic-models"),
        ),
        ObjectRelationalMappingInterface(
            package_name=ObjectRelationalMappingPackage.SEMANTIC_DIGITAL_TWIN,
            repository_root=REPOSITORY_ROOT,
            further_source_folders=(
                Path("domain_models") / "krrood_image" / "src" / "krrood_image",
            ),
        ),
        ObjectRelationalMappingInterface(
            package_name=ObjectRelationalMappingPackage.CRAMPH,
            repository_root=REPOSITORY_ROOT,
        ),
        ObjectRelationalMappingInterface(
            package_name=ObjectRelationalMappingPackage.SEGMIND,
            repository_root=REPOSITORY_ROOT,
        ),
        ObjectRelationalMappingInterface(
            package_name=ObjectRelationalMappingPackage.GISKARDPY,
            repository_root=REPOSITORY_ROOT,
        ),
        ObjectRelationalMappingInterface(
            package_name=ObjectRelationalMappingPackage.CORAPLEX,
            repository_root=REPOSITORY_ROOT,
        ),
        ObjectRelationalMappingInterface(
            package_name=ObjectRelationalMappingPackage.EXPERIMENTS,
            repository_root=REPOSITORY_ROOT,
        ),
        ObjectRelationalMappingInterface(
            package_name=ObjectRelationalMappingPackage.ROBOKUDO,
            repository_root=REPOSITORY_ROOT,
        ),
    )
)
"""
The ORM interfaces of this repository.
"""
