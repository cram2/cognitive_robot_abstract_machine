"""
The code and machine an analysis engine runs on, recorded so a failure can be reproduced
with the same code elsewhere.
"""

from __future__ import annotations

# %% Imports
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum, StrEnum
from importlib.metadata import distributions
from pathlib import Path
from types import ModuleType

from py_trees.behaviour import Behaviour

from robokudo.annotators.core import BaseAnnotator

# %% Probes


class EnvironmentVariable(StrEnum):
    """
    The environment variables a run environment records.
    """

    ROS_DISTRO = "ROS_DISTRO"
    """
    The ROS distribution the process was started in.
    """


class EnvironmentCommand(Enum):
    """
    The commands whose output a run environment records, each with its arguments.
    """

    GIT_COMMIT = ("git", "rev-parse", "HEAD")
    """
    The commit checked out.
    """

    GIT_BRANCH = ("git", "rev-parse", "--abbrev-ref", "HEAD")
    """
    The branch checked out.
    """

    GIT_STATUS = ("git", "status", "--porcelain")
    """
    The changed and untracked files.
    """

    GIT_DIFF = ("git", "diff", "HEAD")
    """
    The uncommitted changes to tracked files.
    """

    GPU = ("nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader")
    """
    The name and driver version of every NVIDIA GPU.
    """

    def output(self, *, working_directory: Path) -> str | None:
        """
        :return: What the command prints when run in ``working_directory``; None if the
            program is not installed or the command fails.
        """
        if shutil.which(self.value[0]) is None:
            return None
        completed = subprocess.run(
            self.value,
            cwd=working_directory,
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode != 0:
            return None
        return completed.stdout.strip()


# %% Source code


@dataclass(kw_only=True)
class SourceVersion:
    """
    The state of the git checkout code runs from; every field is None outside of a git
    checkout.
    """

    checkout_directory: Path
    """
    The top-level directory of the checkout.
    """

    commit: str | None
    """
    The hash of the commit checked out.
    """

    branch: str | None
    """
    The branch checked out.
    """

    changed_files: str | None
    """
    The changed and untracked files, as ``git status --porcelain`` lists them.
    """

    uncommitted_changes: str | None
    """
    The diff of the tracked files against :attr:`commit`.
    """

    @classmethod
    def from_checkout(cls, *, checkout_directory: Path) -> SourceVersion:
        """
        Record the checkout whose top-level directory is ``checkout_directory``.
        """
        return cls(
            checkout_directory=checkout_directory,
            commit=EnvironmentCommand.GIT_COMMIT.output(
                working_directory=checkout_directory
            ),
            branch=EnvironmentCommand.GIT_BRANCH.output(
                working_directory=checkout_directory
            ),
            changed_files=EnvironmentCommand.GIT_STATUS.output(
                working_directory=checkout_directory
            ),
            uncommitted_changes=EnvironmentCommand.GIT_DIFF.output(
                working_directory=checkout_directory
            ),
        )


# %% Loaded code


@dataclass(kw_only=True)
class LoadedCheckouts:
    """
    Finds the git checkouts the modules loaded into this process come from.
    """

    checkout_by_directory: dict[Path, Path | None] = field(default_factory=dict)
    """
    The top-level directory of the checkout each directory looked at lies in, by
    directory; None for a directory outside of any checkout.
    """

    def checkout_directories(self) -> list[Path]:
        """
        :return: The top-level directory of every git checkout a module loaded into this
            process comes from, sorted.
        """
        module_directories = {
            Path(module_file).resolve().parent
            for module in list(sys.modules.values())
            if isinstance(module, ModuleType)
            and (module_file := vars(module).get("__file__")) is not None
        }
        checkouts = {
            self.checkout_directory(directory=directory)
            for directory in module_directories
        }
        return sorted(checkout for checkout in checkouts if checkout is not None)

    def checkout_directory(self, *, directory: Path) -> Path | None:
        """
        :return: The top-level directory of the git checkout ``directory`` lies in;
            None if it lies in none.
        """
        if directory not in self.checkout_by_directory:
            self.checkout_by_directory[directory] = (
                directory
                if (directory / ".git").exists()
                else (
                    None
                    if directory.parent == directory
                    else self.checkout_directory(directory=directory.parent)
                )
            )
        return self.checkout_by_directory[directory]


# %% Annotators


@dataclass(kw_only=True)
class AnnotatorParameters:
    """
    The parameters an annotator of the running analysis engine was configured with.
    """

    annotator_name: str
    """
    The name of the annotator in the behaviour tree.
    """

    annotator_type: str
    """
    The qualified name of the class of the annotator.
    """

    parameters: dict[str, str]
    """
    The text of every parameter, by parameter name.
    """

    @classmethod
    def from_annotator(cls, *, annotator: BaseAnnotator) -> AnnotatorParameters:
        """
        Record the parameters of the descriptor of ``annotator``.
        """
        annotator_type = type(annotator)
        return cls(
            annotator_name=annotator.name,
            annotator_type=f"{annotator_type.__module__}.{annotator_type.__qualname__}",
            parameters={
                name: repr(value)
                for name, value in vars(annotator.descriptor.parameters).items()
            },
        )


# %% Run environment


@dataclass(kw_only=True)
class RunEnvironment:
    """
    The code, configuration and machine an analysis engine runs with.
    """

    recorded_at: datetime
    """
    When the environment was recorded.
    """

    analysis_engine_name: str
    """
    The name of the running analysis engine.
    """

    annotator_parameters: list[AnnotatorParameters]
    """
    The parameters of every annotator in the tree of the analysis engine.
    """

    source_versions: list[SourceVersion]
    """
    Every git checkout a module loaded into the process of the analysis engine comes
    from, such as those of RoboKudo, of the analysis engine and of its annotators.
    """

    python_version: str
    """
    The version of the Python interpreter.
    """

    operating_system: str
    """
    The operating system, as :func:`platform.platform` describes it.
    """

    ros_distribution: str | None
    """
    The ROS distribution; None outside of a ROS environment.
    """

    gpus: str | None
    """
    The name and driver version of every NVIDIA GPU; None without one.
    """

    installed_distributions: dict[str, str | None]
    """
    The version of every installed Python distribution, by distribution name; None for a
    distribution whose metadata names no version.
    """

    @classmethod
    def from_analysis_engine(
        cls, *, analysis_engine_name: str, tree: Behaviour
    ) -> RunEnvironment:
        """
        Record the environment the analysis engine with the behaviour tree ``tree`` runs
        in, from inside its process.
        """
        source_directory = Path(__file__).parent
        return cls(
            recorded_at=datetime.now(),
            analysis_engine_name=analysis_engine_name,
            annotator_parameters=[
                AnnotatorParameters.from_annotator(annotator=behaviour)
                for behaviour in tree.iterate()
                if isinstance(behaviour, BaseAnnotator)
            ],
            source_versions=[
                SourceVersion.from_checkout(checkout_directory=checkout_directory)
                for checkout_directory in LoadedCheckouts().checkout_directories()
            ],
            python_version=sys.version,
            operating_system=platform.platform(),
            ros_distribution=os.environ.get(EnvironmentVariable.ROS_DISTRO),
            gpus=EnvironmentCommand.GPU.output(working_directory=source_directory),
            installed_distributions={
                distribution.metadata.get("Name"): distribution.metadata.get("Version")
                for distribution in distributions()
                if distribution.metadata.get("Name") is not None
            },
        )
