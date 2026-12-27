"""
The rules on the design of classes, methods and modules.
"""

from __future__ import annotations

from enum import IntEnum, StrEnum
from pathlib import Path

from basstler.code_rules.module_level_constant import (
    ModuleLevelConstantChecker,
    TypeDeclaration,
)
from basstler.code_rules.ruff_rules import (
    CheckedModules,
    RuffRule,
    RuffRuleChecker,
    RuffSetting,
)
from basstler.code_rules.rule import Section
from basstler.locations import ProjectLocation
from basstler.playbook.playbook import PlaybookFileVariable
from krrood.adapters import json_serializer
from krrood.adapters.json_serializer import (
    DataclassJSONSerializer,
    SubclassJSONSerializer,
)
from krrood.development_tools.agents.named_code_reference import NamedCodeReference
from krrood.exceptions import DataclassException
from krrood.patterns.classproperty import classproperty
from krrood.patterns.path_enumeration import PathEnumeration
from typing_extensions import ClassVar, Protocol, TypeVar  # noqa: TID251

import krrood


class DesignPrinciplesRules(Section):
    """
    The rules on the design of classes and modules.
    """

    OBJECT_ORIENTED_AND_SOLID = (
        "Use strictly object-oriented design and always apply the SOLID principles:",
        (
            (
                "Single Responsibility: each class and method does one thing. If a "
                "method has cyclomatic complexity in the hundreds, refactor"
            ),
            "Open/Closed: open for extension, closed for modification",
            (
                "Liskov Substitution: subtypes are substitutable for their base types "
                "without breaking behaviour"
            ),
            (
                "Interface Segregation: many small interfaces over one large one. An "
                "interface is an explicit superclass or mixin"
            ),
            (
                "Dependency Inversion: depend on abstractions, not concrete "
                "implementations"
            ),
        ),
    )

    NO_PROTOCOLS = (
        f"Never declare an interface as a {NamedCodeReference(target=Protocol).name}",
        (),
        RuffRuleChecker(
            lint_rules=(RuffRule.BANNED_API,), settings=(RuffSetting.PROTOCOL_BANNED,)
        ),
    )

    MODULAR_AND_DECOUPLED = "Keep code modular and decoupled"

    NO_YAGNI = "Eliminate YAGNI smells"

    HARD_TO_MISUSE_INTERFACES = "Make interfaces hard to misuse"


class MethodsRules(Section):
    """
    The rules on methods.
    """

    @classproperty
    def parent(cls) -> type[Section]:
        return DesignPrinciplesRules

    EXTRACT_METHODS_THAT_EARN_THEIR_ABSTRACTION = (
        "Every method hides what actually runs from the reader, so extract one "
        "only when its abstraction is worth more than reading the executed code in "
        "place"
    )

    ONE_LEVEL_OF_ABSTRACTION = (
        "Keep every statement in a method on the same level of abstraction: a "
        "method either strings together named steps or carries out one step's "
        "detail, never both"
    )

    NO_FORWARDING_METHODS = (
        "Never write a method that only forwards to or renames another call. A "
        "one-line method is allowed only when it implements an abstract method or "
        f"a {NamedCodeReference(target=classproperty).name}, caches its result, or removes duplication - and in the "
        "last case, first try to abstract the duplicated code itself"
    )

    INLINE_SINGLE_CALLER_METHODS = (
        "A method with a single caller must earn its place under these rules; "
        "otherwise inline it"
    )

    DIRECT_ACCESS_TO_OWNED_VALUES = (
        "Never make a caller, a test included, reach a value through a chain of "
        "steps - reading another object's internals, then feeding them back into it "
        "to rebuild what it already knows. Give the class that owns the value one "
        "direct accessor for it, and where the steps cannot be shortened, take them "
        "there once"
    )

    GUARD_CLAUSES = (
        "Reduce nesting and complexity with guard clauses: handle alternative "
        "outputs first by inverting conditions and returning early, so the main "
        "branch holds the main output and the biggest compute. A single level of "
        "abstraction never justifies deep nesting; split the method instead"
    )

    NO_SUPERFLUOUS_NESTING = (
        "Never put an `else` after a branch that returns or raises, nest an `if` "
        "whose condition could join its parent's, or nest blocks more than five deep",
        (),
        RuffRuleChecker(
            lint_rules=(
                RuffRule.SUPERFLUOUS_ELSE_RETURN,
                RuffRule.SUPERFLUOUS_ELSE_RAISE,
                RuffRule.COLLAPSIBLE_IF,
                RuffRule.TOO_MANY_NESTED_BLOCKS,
            ),
            settings=(RuffSetting.PREVIEW_ENABLED,),
        ),
    )


class ExceptionModellingRules(Section):
    """
    The rules on raising and declaring exceptions.
    """

    @classproperty
    def parent(cls) -> type[Section]:
        return DesignPrinciplesRules

    NEVER_TRY_EXCEPT = (
        "Never use try-except; a program in an illegal state raises an appropriate "
        "exception"
    )

    DECLARE_AS_DATACLASSES = "Create meaningful custom exceptions as dataclasses"

    RAISE_CUSTOM_EXCEPTIONS = (
        "Never raise `Exception` itself, and never word an exception's message where "
        "it is raised: its "
        f"{NamedCodeReference(target=DataclassException.error_message).name} words it",
        (),
        RuffRuleChecker(
            lint_rules=(RuffRule.RAISE_VANILLA_CLASS, RuffRule.RAISE_VANILLA_ARGS),
            modules=CheckedModules.OUTSIDE_TESTS,
        ),
    )

    PLACE_IN_THE_CLOSEST_MODULE = (
        "Put each exception in the `exceptions.py` closest to the code that raises it:",
        (
            (
                "An exception raised only within one subpackage goes in that "
                "subpackage's `exceptions.py`; create the file if the subpackage has "
                "none"
            ),
            (
                "An exception raised across several subpackages goes in the "
                "`exceptions.py` of their nearest common package"
            ),
        ),
    )

    NO_ASSERT_OUTSIDE_TESTS = (
        "Never use `assert` outside tests: Python drops it when run with `-O`, so "
        "the check silently disappears. Raise a custom exception instead",
        (),
        RuffRuleChecker(
            lint_rules=(RuffRule.ASSERT,), modules=CheckedModules.OUTSIDE_TESTS
        ),
    )

    SUBCLASS_THE_KRROOD_BASE_CLASS = (
        f"Custom exceptions subclass {NamedCodeReference(target=DataclassException).path}, "
        f"implementing its {NamedCodeReference(target=DataclassException.error_message).name} "
        f"and {NamedCodeReference(target=DataclassException.suggest_correction).name}"
    )


class ConstantsAndClassLevelValuesRules(Section):
    """
    The rules on constants and values shared by a class.
    """

    @classproperty
    def parent(cls) -> type[Section]:
        return DesignPrinciplesRules

    NO_GLOBAL_OR_CLASS_VARIABLES = (
        "Never use global variables, module-level constants or "
        f"{NamedCodeReference(target=ClassVar).name}. Instead:",
        (
            "A fixed set of related values is a module-level enum",
            (
                "A default a caller may want to change is a parameter of the method "
                "that uses it if only that method does, otherwise a dataclass field "
                "with that default. For example, a `Heater` takes `target_temperature: "
                "float = 20.0` as a field instead of declaring "
                "`DEFAULT_TARGET_TEMPERATURE: ClassVar[float] = 20.0`"
            ),
            f"A constant that belongs to a class is a {NamedCodeReference(target=classproperty).name}",
            (
                f"{NamedCodeReference(target=ClassVar).name} is allowed only for state that explicitly has to be shared "
                "and mutable across every instance of a class. This almost never "
                "applies"
            ),
        ),
    )

    NO_MODULE_LEVEL_CONSTANT = (
        "Never assign a name in capitals at module level. A declaration of a type, such "
        f"as a {NamedCodeReference(target=TypeVar).name} or a type alias annotated "
        f"`{TypeDeclaration.TYPE_ALIAS}`, is exempt, since it has to stand there, and so "
        f"is `{PlaybookFileVariable.PLAYBOOK}` in a project's "
        f"`{ProjectLocation.PLAYBOOK.name}`",
        (),
        ModuleLevelConstantChecker(),
    )

    NO_GLOBAL_STATEMENT = (
        "Never rebind a module's variable from a function with `global`",
        (),
        RuffRuleChecker(lint_rules=(RuffRule.GLOBAL_STATEMENT,)),
    )

    USE_KRROOD_CLASSPROPERTY = (
        f"Use the {NamedCodeReference(target=classproperty).name} "
        f"{NamedCodeReference(target=krrood).name} provides"
    )


class StructuredDataRules(Section):
    """
    The rules on representing data with structure instead of bare literals.
    """

    @classproperty
    def parent(cls) -> type[Section]:
        return DesignPrinciplesRules

    PREFER_STRUCTURED_DATA = (
        "Structured data is the default over bare strings, hardcoded values and "
        "meaningless numbers: reach for the structured form first and justify the "
        "literal, never the other way round"
    )

    NAMED_STRINGS_ARE_ENUMS = (
        "A string that names a fixed thing - a payload key, a state, a label, a "
        "filename, an environment variable, a command flag, a status - is a "
        f"{NamedCodeReference(target=StrEnum).name} member. A value spelled in two places has no single source to "
        "rename, and nothing fails when the two drift apart"
    )

    TYPED_ENUM_VALUES = (
        "When the values are more than text - paths, numbers - give the enum "
        "values of that type, mixing the type in "
        f"({NamedCodeReference(target=IntEnum).name}, {NamedCodeReference(target=StrEnum).name})"
    )

    NO_MAGIC_NUMBERS = (
        "A magic number becomes an enum member, a field default or a "
        f"{NamedCodeReference(target=classproperty).name}; a bare literal that carries meaning is unreadable where "
        "it is used and unsearchable everywhere else"
    )

    MIRROR_FOREIGN_DATA = (
        "Data whose shape someone else controls - an API response, a configuration "
        "file - is mirrored in dataclasses and parsed by a `from_json` "
        "classmethod, so the field names and the access path into the payload are "
        "written once"
    )

    NO_POSITIONAL_TUPLES = (
        "A tuple whose positions carry meaning becomes a dataclass, or an enum "
        "when the positions are a fixed set of alternatives rather than fields"
    )

    LONG_LITERALS_IN_FILES = (
        "A long literal document - a query, a template, a schema - lives in a file "
        "of its own type and is read in, never embedded as a string"
    )

    SUBCLASS_PATH_ENUMERATION = (
        f"A path enum subclasses {NamedCodeReference(target=PathEnumeration).path}, so every "
        f"path derived from a member is a plain {NamedCodeReference(target=Path).name}; its "
        "members' `name` is the path's last component, so read the member name "
        "as `_name_`"
    )


class SerializationRules(Section):
    """
    The rules on converting our own classes to and from a stored form.
    """

    @classproperty
    def parent(cls) -> type[Section]:
        return DesignPrinciplesRules

    ROUND_TRIP_JSON_WITH_KRROOD = (
        "JSON that our own classes round-trip goes through "
        f"{NamedCodeReference(target=json_serializer).path}: use "
        f"{NamedCodeReference(target=DataclassJSONSerializer).name} wherever it can "
        "(de)serialize the class; where a class needs more, subclass "
        f"{NamedCodeReference(target=SubclassJSONSerializer).name} and build on "
        f"{NamedCodeReference(target=DataclassJSONSerializer).name}'s "
        f"{NamedCodeReference(target=DataclassJSONSerializer.to_json).name}/"
        f"{NamedCodeReference(target=DataclassJSONSerializer.from_json).name}. Never "
        "hand-write field-by-field "
        f"{NamedCodeReference(target=SubclassJSONSerializer.to_json).name}/"
        f"{NamedCodeReference(target=SubclassJSONSerializer.from_json).name}"
    )
