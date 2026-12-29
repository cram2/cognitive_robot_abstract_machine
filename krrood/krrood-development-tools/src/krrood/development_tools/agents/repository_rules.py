"""
The rules a repository following krrood's conventions is held to.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from basstler.code_rules import rules as basstler_rules
from basstler.code_rules.rule_module import RuleModule
from basstler.code_rules.ruleset import CodeRuleset
from basstler.playbook.playbook import DefaultPlaybook, Playbook
from krrood.development_tools.agents import shipped_rules
from krrood.development_tools.agents.repository_files import (
    RepositoryInstructionsFile,
)
from krrood.development_tools.declaration_module import DeclarationModule


@dataclass(kw_only=True, frozen=True)
class RepositoryRules:
    """
    The rules krrood ships, followed by the ones a repository declares in its
    :attr:`RepositoryInstructionsFile.PROJECT_RULES` module.
    """

    repository_root: Path
    """
    The directory holding the module.
    """

    @property
    def rulesets(self) -> tuple[CodeRuleset, ...]:
        """
        The shipped rules, then the repository's own if it declares any.
        """
        shipped = CodeRuleset(rule_module=RuleModule(module=shipped_rules))
        project_rules = DeclarationModule.import_from(
            directory=self.repository_root,
            module_name=RepositoryInstructionsFile.PROJECT_RULES,
        )
        if project_rules is None:
            return (shipped,)
        return shipped, CodeRuleset(rule_module=project_rules)

    @property
    def playbook(self) -> Playbook:
        """
        Basstler's default playbook with the :attr:`rulesets` in place of the rules
        basstler itself follows.
        """
        return (
            DefaultPlaybook()
            .without_components(
                CodeRuleset(rule_module=RuleModule(module=basstler_rules))
            )
            .add_components(*self.rulesets)
        )
