"""
A repository's own playbook, choosing krrood's rules and the repository's own.
"""

from __future__ import annotations

from pathlib import Path

from krrood.development_tools.agents.repository_rules import RepositoryRules

BASSTLER_PLAYBOOK = RepositoryRules(repository_root=Path(__file__).parent).playbook
