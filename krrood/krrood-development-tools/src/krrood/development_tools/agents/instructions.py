"""
Generates the ``SKILL.md`` of each skill a repository declares.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from basstler.code_rules.commands import CodeRulesCommand
from basstler.code_rules.rule import Section
from basstler.code_rules.ruleset import ProjectCodeRules
from krrood.code_generation.generator import CodeGenerator
from krrood.development_tools.agents.repository_files import (
    RepositoryInstructionsFile,
)
from krrood.development_tools.agents.skill import Skill
from krrood.development_tools.declaration_module import DeclarationModule
from krrood.development_tools.generated_file import GeneratedFile
from krrood.development_tools.subcommand import Subcommand
from krrood.patterns.path_enumeration import PathEnumeration

# %% file contents


class TemplateFile(PathEnumeration):
    """
    The templates the generated files are rendered from.
    """

    SKILL = Path(__file__).parent / "templates" / "skill.md.jinja"
    """
    The content of a ``SKILL.md``: the skill's front matter and introduction, then its
    rules under the headings of their sections, each one level below the title.
    """


# %% skills


@dataclass(kw_only=True)
class SkillInstructions(GeneratedFile):
    """
    The ``SKILL.md`` of one skill of a repository.
    """

    repository_root: Path
    """
    The directory the skill's :attr:`Skill.path` is relative to.
    """

    skill: type[Skill]
    """
    The skill the file instructs.
    """

    disabled_rules: tuple[Section, ...] = ()
    """
    The rules the repository does not follow, which the file leaves out.
    """

    @property
    def path(self) -> Path:
        return self.repository_root / self.skill.path

    @property
    def text(self) -> str:
        return CodeGenerator(template_directory=str(TemplateFile.SKILL.parent)).render(
            template_name=TemplateFile.SKILL.name,
            skill=self.skill,
            sections=self.skill.sections,
            disabled_rules=self.disabled_rules,
            generate_command=Subcommand.SKILLS.invocation,
            check_command=CodeRulesCommand.CHECK.invocation,
        )


@dataclass(kw_only=True)
class RepositorySkills:
    """
    The skills a repository declares in its :attr:`RepositoryInstructionsFile.PROJECT_SKILLS`
    module.
    """

    repository_root: Path
    """
    The directory holding the module, which the skills' paths are relative to.
    """

    @property
    def instructions(self) -> list[SkillInstructions]:
        """
        The ``SKILL.md`` of every declared skill, without the rules the repository
        disables, in alphabetical order of their names; none if the repository has
        no such module.
        """
        project_skills = DeclarationModule.import_from(
            directory=self.repository_root,
            module_name=RepositoryInstructionsFile.PROJECT_SKILLS,
        )
        if project_skills is None:
            return []
        disabled_rules = ProjectCodeRules.from_project(
            project_root=self.repository_root
        ).disabled_rules
        return [
            SkillInstructions(
                repository_root=self.repository_root,
                skill=skill,
                disabled_rules=disabled_rules,
            )
            for skill in sorted(
                project_skills.defined_subclasses(base=Skill),
                key=lambda skill: skill.name,
            )
        ]
