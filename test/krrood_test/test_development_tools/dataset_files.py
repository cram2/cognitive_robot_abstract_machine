"""
The input files of the development tools tests.
"""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path

from krrood.patterns.path_enumeration import PathEnumeration


class DatasetFile(PathEnumeration):
    """
    The input files of this suite, under its ``dataset`` directory.
    """

    UNFORMATTED_MODULE = Path(__file__).parent / "dataset" / "unformatted_module.py"
    """
    A module ruff and docformatter both change, and agree on.
    """

    FORMATTED_MODULE = Path(__file__).parent / "dataset" / "formatted_module.py"
    """
    :attr:`UNFORMATTED_MODULE` after formatting.
    """

    DOCSTRING_CONFLICTING_MODULE = (
        Path(__file__).parent / "dataset" / "docstring_conflicting_module.py"
    )
    """
    A module whose docformatter output ruff changes again.
    """

    INVALID_SYNTAX_MODULE = (
        Path(__file__).parent / "dataset" / "invalid_syntax_module.py"
    )
    """
    A module ruff rejects.
    """

    HAND_WRITTEN_RULES = Path(__file__).parent / "dataset" / "hand_written_rules.md"
    """
    An ``AGENTS.md`` written by hand.
    """

    PROJECT_RULES_MODULE = Path(__file__).parent / "dataset" / "project_rules_module.py"
    """
    A module declaring a repository's own rules.
    """

    PROJECT_RULES_IMPORTING_REPOSITORY = (
        Path(__file__).parent / "dataset" / "project_rules_importing_repository.py"
    )
    """
    A module declaring a repository's own rules from the wording of another module of
    that repository.
    """

    PROJECT_PLAYBOOK = Path(__file__).parent / "dataset" / "project_playbook.py"
    """
    A repository's playbook choosing krrood's rules and the repository's own.
    """

    REPOSITORY_WORDING = Path(__file__).parent / "dataset" / "repository_wording.py"
    """
    The module of the repository that :attr:`PROJECT_RULES_IMPORTING_REPOSITORY` imports.
    """

    DEPENDENT_WORKSPACE = Path(__file__).parent / "dataset" / "dependent_workspace"
    """
    A workspace whose members ``base``, ``middle`` and ``top`` depend on each other in a
    chain, next to ``side``, which depends on none, and ``family``, whose members
    ``family-core`` and ``family-extra`` nest in its directory.
    """

    LIBRARY_TEST_RUNS = Path(__file__).parent / "dataset" / "library_test_runs"
    """
    Tests a library's test run is checked with, run in a pytest process of their own.
    """

    PROJECT_SKILLS_MODULE = (
        Path(__file__).parent / "dataset" / "project_skills_module.py"
    )
    """
    A module declaring a repository's skills.
    """

    SKILL_TEXT = Path(__file__).parent / "dataset" / "skill_text.md"
    """
    The ``SKILL.md`` of the deploying skill of :attr:`PROJECT_SKILLS_MODULE`, with
    ``{generate_command}`` and ``{source_path}`` standing for the command generating it
    and the path of the module declaring it.
    """

    SHORT_PROSE_DISABLING_PYPROJECT = (
        Path(__file__).parent / "dataset" / "short_prose_disabling_pyproject.toml"
    )
    """
    A ``pyproject.toml`` disabling the rule that keeps docstrings and comments short.
    """

    PROJECT_ISSUE_FORMS_MODULE = (
        Path(__file__).parent / "dataset" / "project_issue_forms_module.py"
    )
    """
    A module declaring a repository's issue forms.
    """

    ISSUE_FORM_TEXT = Path(__file__).parent / "dataset" / "issue_form_text.yml"
    """
    The file of the crash report form of :attr:`PROJECT_ISSUE_FORMS_MODULE`, with
    ``{generate_command}`` and ``{source_path}`` standing for the command generating it
    and the path of the module declaring it.
    """

    ISSUE_FORM_WITHOUT_TYPE_TEXT = (
        Path(__file__).parent / "dataset" / "issue_form_without_type_text.yml"
    )
    """
    The file of the announcement form of :attr:`PROJECT_ISSUE_FORMS_MODULE`, which sets
    no issue type, with the placeholders of :attr:`ISSUE_FORM_TEXT`.
    """

    CRASH_REPORT_ISSUE_BODY = (
        Path(__file__).parent / "dataset" / "crash_report_issue_body.md"
    )
    """
    The body GitHub gives an issue opened with the crash report form of
    :attr:`PROJECT_ISSUE_FORMS_MODULE`, answering both of its fields.
    """

    CRASH_REPORT_UNANSWERED_ISSUE_BODY = (
        Path(__file__).parent / "dataset" / "crash_report_unanswered_issue_body.md"
    )
    """
    :attr:`CRASH_REPORT_ISSUE_BODY` with its optional script left empty.
    """

    CRASH_REPORT_SCRIPT = Path(__file__).parent / "dataset" / "crash_report_script.py"
    """
    The script :attr:`CRASH_REPORT_ISSUE_BODY` answers with, without its code fence.
    """


class DatasetMarker(StrEnum):
    """
    Comments marking lines of the dataset files that a test expects a finding on.
    """

    VIOLATION = "# reported"
    """
    A line on which a :class:`ViolationSnippet` breaks its rule.
    """


class ViolationSnippet(PathEnumeration):
    """
    The Python sources that each break the shipped rule they are named after, on the
    lines marked with :attr:`DatasetMarker.VIOLATION`.
    """

    DIRECTORY = Path(__file__).parent / "dataset" / "rule_violations"
    """
    The directory holding the snippets.
    """

    MUTABLE_DEFAULT = DIRECTORY / "mutable_default.py"
    """
    A function defaulting a parameter to a list, which also asserts on an unmarked line.
    """

    ASSERTION = DIRECTORY / "assertion.py"
    """
    A function checking a precondition with ``assert``.
    """

    MISSING_TYPE_HINTS = DIRECTORY / "missing_type_hints.py"
    """
    Every kind of parameter and return value left unannotated once, and a function
    annotated with ``Any``.
    """

    TYPING_CONSTRUCTS = DIRECTORY / "typing_constructs.py"
    """
    Imports from ``typing`` and annotations with its generic aliases.
    """

    MISSING_FUTURE_IMPORT = DIRECTORY / "missing_future_import.py"
    """
    A module without the import of postponed annotations.
    """

    QUOTED_ANNOTATIONS = DIRECTORY / "quoted_annotations.py"
    """
    A module postponing its annotations that still quotes a parameter and a return type.
    """

    RELATIVE_IMPORTS = DIRECTORY / "relative_imports.py"
    """
    Imports of modules of the same package, written relatively.
    """

    UNITTEST_CASE = DIRECTORY / "unittest_case.py"
    """
    A test on :class:`unittest.TestCase` using its assertion methods.
    """

    IMPORT_AFTER_CODE = DIRECTORY / "import_after_code.py"
    """
    An import after code has run, next to the blocks of imports that may follow
    other imports.
    """

    PROTOCOL_INTERFACE = DIRECTORY / "protocol_interface.py"
    """
    Interfaces declared as protocols, imported by name and through their module.
    """

    MUTABLE_DATACLASS_DEFAULT = DIRECTORY / "mutable_dataclass_default.py"
    """
    A dataclass field defaulting to a list, next to one using a default factory.
    """

    VANILLA_EXCEPTIONS = DIRECTORY / "vanilla_exceptions.py"
    """
    :class:`Exception` raised itself and a message worded where it is raised, next to
    a custom exception.
    """

    GLOBAL_STATEMENT = DIRECTORY / "global_statement.py"
    """
    A function rebinding a module variable.
    """

    BUILTIN_NAMES = DIRECTORY / "builtin_names.py"
    """
    A variable, a parameter and a method named after builtins.
    """

    BUILTIN_IMPORT_NAMES = DIRECTORY / "builtin_import_names.py"
    """
    An import and a lambda parameter named after builtins.
    """

    REBOUND_NAMES = DIRECTORY / "rebound_names.py"
    """
    An import bound twice, a loop variable assigned in its loop, a loop over a
    parameter's name and a loop over an import's name.
    """

    STANDARD_LIBRARY_NAME = DIRECTORY / "standard_library_name.py"
    """
    A module that breaks no rule but its name, once copied under the name of a standard
    library module.
    """

    SUPERFLUOUS_NESTING = DIRECTORY / "superfluous_nesting.py"
    """
    An ``else`` after a return and after a raise, an ``if`` that could join its
    parent's, and blocks nested six deep.
    """

    COMMENTED_OUT_CODE = DIRECTORY / "commented_out_code.py"
    """
    A line of code commented out, next to an explaining comment.
    """

    TYPE_CHECKING_RUNTIME_IMPORT = DIRECTORY / "type_checking_runtime_import.py"
    """
    Imports under ``TYPE_CHECKING``, one of them used when the module runs.
    """

    MODULE_LEVEL_CONSTANT = DIRECTORY / "module_level_constant.py"
    """
    A module declaring a constant and a type variable, which passes.
    """
