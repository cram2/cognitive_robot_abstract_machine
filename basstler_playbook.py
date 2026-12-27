"""
What this repository runs basstler with: the rules krrood ships and those in
``agent_rules.py``, in place of the rules basstler itself follows.
"""

from __future__ import annotations

from importlib.util import find_spec
from pathlib import Path

from basstler.playbook.playbook import DefaultPlaybook

# basstler's Claude Code plugin reads this file too, from an environment of its own that
# holds no development tools of krrood.
if find_spec("krrood.development_tools") is None:
    BASSTLER_PLAYBOOK = DefaultPlaybook()
else:
    from krrood.development_tools.agents.repository_rules import RepositoryRules

    BASSTLER_PLAYBOOK = RepositoryRules(repository_root=Path(__file__).parent).playbook
