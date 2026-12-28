"""
The modules in which krrood or a repository declares rules, skills or issue forms.
"""

from __future__ import annotations

import importlib
import importlib.machinery
import sys
from dataclasses import dataclass
from pathlib import Path

from basstler.code_rules.rule_module import RuleModule


@dataclass(kw_only=True, frozen=True)
class DeclarationModule(RuleModule):
    """
    A module, or a package with all of its modules, declaring sections of ``AGENTS.md``,
    skills or issue forms.
    """

    @classmethod
    def import_from(
        cls, *, directory: Path, module_name: str
    ) -> DeclarationModule | None:
        """
        Import a module or package from a directory, once per process unless it fails.

        The directory joins the import path, so the module can import the rest of its
        repository without the repository being installed.

        :param directory: The directory holding the module or package.
        :param module_name: The name of the module or package.
        :return: The imported module; none if the directory holds neither.
        """
        specification = importlib.machinery.PathFinder.find_spec(
            module_name, [str(directory)]
        )
        if specification is None:
            return None
        if str(directory) not in sys.path:
            sys.path.insert(0, str(directory))
        return cls(module=importlib.import_module(module_name))

    def defined_subclasses[Declaration](
        self, *, base: type[Declaration]
    ) -> list[type[Declaration]]:
        """
        :param base: The class whose subclasses are looked for.
        :return: The subclasses of the base defined in :attr:`modules`, in definition
            order; subclasses a module only imports are not among them.
        """
        return [
            value
            for module in self.modules
            for value in vars(module).values()
            if isinstance(value, type)
            and issubclass(value, base)
            and value.__module__ == module.__name__
        ]
