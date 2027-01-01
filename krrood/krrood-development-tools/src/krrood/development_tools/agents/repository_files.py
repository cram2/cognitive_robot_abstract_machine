"""
The modules a repository declares its agent instructions in.
"""

from __future__ import annotations

from enum import StrEnum


class RepositoryInstructionsFile(StrEnum):
    """
    The modules a repository's agent instructions are generated from, by their names at
    the repository's root.
    """

    PROJECT_RULES = "agent_rules"
    """
    The module or package declaring the repository's own rules: the sections defined in
    it.
    """

    PROJECT_SKILLS = "agent_skills"
    """
    The module or package ``krrood skills`` imports to find the repository's skills: the
    skills defined in it.
    """
