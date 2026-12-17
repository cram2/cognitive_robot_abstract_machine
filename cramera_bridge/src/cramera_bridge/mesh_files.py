"""
The file on this machine a mesh shape is read from, whether its filename is a path or a
``package://`` reference.
"""

from __future__ import annotations

from pathlib import Path

from typing_extensions import Optional

from semantic_digital_twin.exceptions import ParsingError
from semantic_digital_twin.world_description.geometry import Mesh


def existing_mesh_file(mesh: Mesh) -> Optional[Path]:
    """
    :param mesh: A mesh shape.
    :return: The file on this machine the shape is read from, as CRAM resolves its
        filename, a ``package://`` reference included, or None when there is none.
    """
    if not mesh.filename:
        return None
    try:
        path = mesh.local_file
    except ParsingError:
        return None
    return path if path.is_file() else None
