"""
The rules on code style and naming.
"""

from __future__ import annotations

import ast
import dataclasses
from enum import Enum

from basstler.code_rules.field_accessor_definition import (
    HandWrittenFieldAccessorChecker,
)
from basstler.code_rules.leading_preposition import (
    LeadingPreposition,
    LeadingPrepositionChecker,
)
from basstler.code_rules.positional_parameters import (
    PositionalFieldsChecker,
    PositionalParametersChecker,
)
from basstler.code_rules.ruff_rules import RuffRule, RuffRuleChecker
from basstler.code_rules.rule import Section
from krrood.development_tools.agents.named_code_reference import NamedCodeReference
from krrood.patterns.called_positionally import called_positionally
from krrood.patterns.classproperty import classproperty
from krrood.patterns.dataclass_field_descriptor import (
    DataclassFieldDescriptor,
    DataclassFieldDescriptorOwner,
)


class CodeStyleRules(Section):
    """
    The rules on the shape of code.
    """

    USE_DATACLASSES = "Always use dataclasses"

    DIVIDE_FILES_INTO_SECTIONS = (
        "Divide every file, source and test, into sections with `# %% <short "
        "description>` headers (e.g. `# %% same-noun disambiguation`), never "
        "decorative box-drawing dividers"
    )

    GROUP_PRIMITIVES_INTO_DATACLASSES = (
        "A group of primitives that travels together, or a return type that keeps "
        "being repeated, becomes a dataclass"
    )

    NEVER_DUPLICATE_CODE = (
        "Never duplicate code. Never put methods in a catch-all module such as "
        "`utils.py`; move them onto the class that owns the behaviour"
    )

    ACCESS_ATTRIBUTES_DIRECTLY = (
        f"Access attributes with `.`, never with {NamedCodeReference(target=getattr).name}, and "
        "never wrap "
        "attribute access in try-except"
    )

    NO_MUTABLE_DEFAULT_ARGUMENTS = (
        "Never use mutable objects as default arguments or dataclass field defaults",
        (),
        RuffRuleChecker(
            lint_rules=(
                RuffRule.MUTABLE_ARGUMENT_DEFAULT,
                RuffRule.MUTABLE_DATACLASS_DEFAULT,
            )
        ),
    )

    KEYWORD_ONLY_DATACLASS_FIELDS = (
        "Every dataclass is declared with `kw_only=True`, so its fields are passed "
        f"by keyword. A dataclass an {NamedCodeReference(target=Enum).name} mixes in is exempt, "
        "since the enum passes its member values positionally",
        (),
        PositionalFieldsChecker(),
    )

    KEYWORD_ONLY_METHOD_PARAMETERS = (
        "Every parameter of a method after `self` or `cls` is keyword-only: a `*` "
        "comes before them, as in `def move_to(self, *, target: Pose)`. Dunder "
        "methods, property setters and deleters, and methods that a standard "
        "library or third-party base class defines or dispatches to by name, such "
        f"as the `visit_` methods of {NamedCodeReference(target=ast.NodeVisitor).path}, are "
        "exempt, since Python or that library passes their arguments positionally. "
        "Mark any other method a caller outside our control calls positionally, "
        "such as a method applied as a decorator, with "
        f"{NamedCodeReference(target=called_positionally).path}",
        (),
        PositionalParametersChecker(),
    )

    BUILD_FIELD_DESCRIPTORS_ON_THE_BASE_CLASS = (
        "A descriptor that manages a dataclass field subclasses "
        f"{NamedCodeReference(target=DataclassFieldDescriptor).path}, implementing "
        f"{NamedCodeReference(target=DataclassFieldDescriptor.read).name} and "
        f"{NamedCodeReference(target=DataclassFieldDescriptor.write).name}, and the owning class "
        f"inherits {NamedCodeReference(target=DataclassFieldDescriptorOwner).name} so its "
        "subclasses keep the descriptor"
    )

    NO_HAND_WRITTEN_FIELD_ACCESSORS = (
        f"Never define `__set__` in a class other than "
        f"{NamedCodeReference(target=DataclassFieldDescriptor).name}, and never manage a "
        "dataclass field `value` or `_value` with a property setter `value`",
        (),
        HandWrittenFieldAccessorChecker(),
    )

    NEVER_REIMPLEMENT = (
        "Never reimplement what the codebase or an existing dependency already "
        "provides. When searching for it, never cut off the output of grep or "
        "other searches; narrow the search instead"
    )


class NamingRules(Section):
    """
    The rules on naming.
    """

    @classproperty
    def parent(cls) -> type[Section]:
        return CodeStyleRules

    CORRECT_SIMPLE_DESCRIPTIVE_NAMES = (
        "Names are technically correct, simple and descriptive, in that order. An "
        "inaccurate name is worse than a vague one, because a reader who trusts it "
        "stops reading"
    )

    NAMES_READ_ON_THEIR_OWN = (
        "The name of a field, method or function stays correct and understandable "
        "when read on its own, without its class or a keyword argument next to it "
        "- after `value = instance.attribute`, in a log line, in a traceback, or "
        "when passed on positionally. A `Pipe` field `size` says nothing once it "
        "leaves the class; `inner_diameter` does. A `Pipe` method `check` says "
        "nothing in a traceback, which never shows `Pipe.check`; `check_for_leaks` "
        "does. A generic word that would fit anything never passes this test"
    )

    NO_LEADING_PREPOSITIONS = (
        "Never begin a function or method name with one of the prepositions "
        + ", ".join(f"`{preposition}_`" for preposition in LeadingPreposition)
        + ": the phrase it starts is only finished by the class name in front of it",
        (),
        LeadingPrepositionChecker(),
    )

    NO_TRAILING_PREPOSITIONS = (
        "Never end a function or method name with a preposition that only its first "
        "argument finishes, such as `bottom_of(body)`: name what it returns or does, "
        "such as `bottom_height(body)`. A preposition that belongs to the verb, as "
        "in `look_for` or `is_contained_in`, is part of the name"
    )

    RESERVE_FROM_AND_TO_FOR_CONVERSIONS = (
        "Begin a function or method name with `from_` or `to_` only for an "
        "alternative constructor or a conversion, such as `from_json` or `to_json`"
    )

    USE_PLAIN_WORDS = (
        "Use the plain word every reader already knows. Use a specialist, "
        "metaphorical or in-house term only where it is genuinely the precise "
        "word, never as shorthand between the people who were in the discussion"
    )

    USE_THE_DOMAIN_WORD = (
        "Where the domain or file format already has a word for something, use "
        "that word"
    )

    NEVER_ABBREVIATE = "Never abbreviate an identifier"

    NAME_WHAT_NOT_HOW = (
        "A name says *what* a thing is or does - never *how* it does it, *when* it "
        "runs, or the layer or mechanism it is built on. Keep it short"
    )

    NO_FOREIGN_VOCABULARY = (
        "A name whose meaning has to be looked up elsewhere is wrong. Never adopt "
        "another system's vocabulary as an identifier of ours: name the thing for "
        "what it is here, and explain a foreign shape in the docstring"
    )

    VERB_AND_NOUN_PHRASES = (
        "Methods are verb phrases for what they do; classes and attributes are "
        "noun phrases for what they are. Name a field for its subject, not for the "
        "shape of its value"
    )

    ONE_NAME_PER_OPERATION = (
        "One operation has one name throughout a module. Where callers depend on "
        "that name, declare it in a base class instead of leaving it a convention "
        "each class is trusted to follow"
    )

    NAME_ENUM_MEMBERS_FOR_THEIR_SITUATION = (
        "Name an enum member for the situation it means, not for the function it "
        "dispatches to or the text it renders"
    )

    NO_REPEATED_WORDS = (
        "Never repeat the enclosing type's name in its members, or the same word "
        "twice within one name"
    )

    NEVER_SHADOW_BOUND_NAMES = (
        "Never take an identifier the language or something in scope already "
        f"binds: {NamedCodeReference(target=Enum).name} reserves `name`, a parameter `field` "
        f"shadows {NamedCodeReference(target=dataclasses.field).path}, a field shadows a method of the same name. These "
        "fail at runtime or silently, not at import"
    )

    NO_BUILTIN_NAMES = (
        "Never name a variable, parameter, attribute or import after a builtin such "
        "as `id` or `type`, nor a top-level module after a module of the standard "
        "library",
        (),
        RuffRuleChecker(
            lint_rules=(
                RuffRule.BUILTIN_VARIABLE_SHADOWING,
                RuffRule.BUILTIN_ARGUMENT_SHADOWING,
                RuffRule.BUILTIN_ATTRIBUTE_SHADOWING,
                RuffRule.BUILTIN_IMPORT_SHADOWING,
                RuffRule.STDLIB_MODULE_SHADOWING,
                RuffRule.BUILTIN_LAMBDA_ARGUMENT_SHADOWING,
            )
        ),
    )

    NO_REBOUND_NAMES = (
        "Never bind a name again before it is used, assign to a loop variable inside "
        "its loop, or reuse a parameter or an import as a loop, `with` or `except` "
        "target",
        (),
        RuffRuleChecker(
            lint_rules=(
                RuffRule.IMPORT_SHADOWED_BY_LOOP_VARIABLE,
                RuffRule.REDEFINED_WHILE_UNUSED,
                RuffRule.REDEFINED_ARGUMENT_FROM_LOCAL,
                RuffRule.REDEFINED_LOOP_NAME,
            )
        ),
    )

    FINISH_RENAMES = (
        "A rename is finished only when every reader of the old name, docstrings "
        "and comments included, uses the new one and the tests pass. A mechanical "
        "rename across a file is exactly where a method and a field converge on "
        "one name"
    )

    SUSPECT_VAGUE_CODE = (
        "When no honest specific name exists, suspect the code, not your "
        "vocabulary: a thing that can only be described vaguely usually has no "
        "single subject (a container for whatever its caller passed, a function "
        "doing two jobs). Remove it instead of hunting for a better word"
    )
