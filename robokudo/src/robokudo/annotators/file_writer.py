"""
Sensor data storage to filesystem.

This module provides an annotator for:

* Storing sensor data to local filesystem
* Supporting color and depth images
* Saving camera calibration info
* Using consistent naming schemes

The module uses:

* OpenCV image writing
* JSON serialization
* Timestamp-based filenames
* Configurable storage paths

.. note::
   Designed to work with robokudo.io.file_reader_interface.
"""

# %% Imports
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from timeit import default_timer

from py_trees.common import Status

from robokudo.annotators.core import BaseAnnotator
from robokudo.datastructures.annotator_descriptor import AnnotatorDescriptor
from robokudo.datastructures.annotator_parameters import AnnotatorParameters
from robokudo.io.frame_files import FrameFileWriter

# %% FileWriter parameters

logger = logging.getLogger(__name__)


@dataclass(kw_only=True)
class FileWriterParameters(AnnotatorParameters):
    """Parameters for configuring file storage."""

    target_directory: str = "/tmp/"
    """Directory to store files in"""

    filename_prefix: str = "rk_"
    """Prefix for generated filenames, make sure that this matches the FileReader filename_prefix"""


# %% FileWriter descriptor


@dataclass(kw_only=True)
class FileWriterDescriptor(AnnotatorDescriptor[FileWriterParameters]):
    """Declarative configuration of :class:`FileWriter`."""

    parameters: FileWriterParameters = field(
        default_factory=FileWriterParameters.from_defaults
    )
    """Effective settings initialized from application and annotator defaults."""


# %% FileWriter annotator


@dataclass(kw_only=True, eq=False)
class FileWriter(BaseAnnotator[FileWriterDescriptor]):
    """
    Sensor data storage to filesystem.

    This module provides methods to store sensor data into the local filesystem.
    This way you can work on recorded data without having to use bag files.
    It is intended to be used with robokudo.io.file_reader_interface

    .. note::
       Target directory must exist and be writable.
    """

    initialized: bool = field(default=False, init=False, repr=False)
    """Whether the configured output directory is available."""

    target_directory_path: Path = field(init=False, repr=False)
    """Resolved directory receiving the generated files."""

    def __post_init__(self) -> None:
        """Initialize annotator resources after :meth:`robokudo.annotators.core.BaseAnnotator.__post_init__`."""
        super().__post_init__()

        self.rk_logger.debug("%s.__init__()" % self.__class__.__name__)
        self.rk_logger.debug(
            f"Writing files to {self.descriptor.parameters.target_directory}"
        )
        self.target_directory_path: Path = Path(
            self.descriptor.parameters.target_directory
        )

        if self.target_directory_path.exists() and self.target_directory_path.is_dir():
            self.initialized = True
        else:
            self.rk_logger.error(
                f"{self.descriptor.parameters.target_directory} is not existing or not a directory"
            )

    def update(self) -> Status:
        """
        Store the RGB-D frame of the CAS with :class:`~robokudo.io.frame_files.FrameFileWriter`.

        :return: SUCCESS after storing, FAILURE if not initialized
        """
        start_timer = default_timer()

        if not self.initialized:
            logger.error(
                "FileWriter has not been properly instantiated. Check error log for __init__ errors."
            )
            return Status.FAILURE

        FrameFileWriter(
            target_directory=self.target_directory_path,
            filename_prefix=self.descriptor.parameters.filename_prefix,
        ).write_frame(cas=self.get_cas())

        end_timer = default_timer()
        self.feedback_message = f"Processing took {(end_timer - start_timer):.4f}s"
        return Status.SUCCESS
