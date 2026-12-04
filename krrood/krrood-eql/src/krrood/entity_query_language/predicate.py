"""
Predicates and symbolic function utilities for the Entity Query Language.

This module defines predicate classes for boolean checks and a decorator to build
symbolic expressions from regular Python functions when variables are present.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import wraps

from typing_extensions import (
    Callable,
    Iterator,
    Optional,
    Any,
    Type,
    Tuple,
    ClassVar,
    Mapping,
    Sized,
    TYPE_CHECKING,
    Dict,
    Union,
    Generic,
    TypeVar,
    Self,
)

if TYPE_CHECKING:
    from krrood.entity_query_language.verbalization.fragments.base import (
        VerbalizationFragment,
    )

from krrood.class_diagrams.call_arguments import CallArguments
from krrood.class_diagrams.call_signature import CallSignature
from krrood.entity_query_language.utils import T
from krrood.entity_query_language.core.variable import (
    Variable,
    InstantiatedVariable,
    Literal,
)
from krrood.entity_query_language.core.base_expressions import (
    Operand,
    Selectable,
    SymbolicExpression,
)
from krrood.entity_query_language.core.base_expressions import Selectable
from krrood.entity_query_language.core.bound_value import HasBoundValue
from krrood.entity_query_language.evaluation_context import EvaluationContext
from krrood.entity_query_language.ground_term import CallTerm
from krrood.entity_query_language.utils import camel_case_to_words
from krrood.entity_query_language.exceptions import ResultTypeCannotBeDetermined
from krrood.entity_query_language.property_return_statement import (
    get_accessed_attribute_name_in_return_statement_of_property,
)
from krrood.patterns.classproperty import classproperty
from krrood.patterns.subclass_safe_generic import SubClassSafeGeneric
from krrood.symbol_graph.symbol_graph import Symbol


def symbolic_function(
    function: Callable[..., T],
) -> Callable[..., Variable[T]] | T:
    """
    Function decorator that constructs a symbolic expression representing the function
    call when inside a symbolic_rule context.

    When symbolic mode is active, calling the method returns a Call instance which is a
    SymbolicExpression bound to representing the method call that is not evaluated until
    the evaluate() method is called on the query/rule.

    :param function: The function to decorate.
    :return: The decorated function.
    """

    signature = CallSignature.from_callable(callee=function)

    @wraps(function)
    def wrapper(*args, **kwargs) -> Any | None:
        all_kwargs = signature.bind_by_name(
            arguments=CallArguments(positional=args, keyword=kwargs)
        )
        if _any_argument_is_an_operand(all_kwargs):
            return InstantiatedVariable(
                _factory_=function,
                _declared_factory_=wrapper,
                _kwargs_=all_kwargs,
            )
        return function(*args, **kwargs)

    return wrapper


def symbolic_callable_to_function(
    symbolic_callable: type[SymbolicCallable],
) -> Callable[..., Any]:
    """:return: a function that calls *symbolic_callable* -- the class-form counterpart of the
    :func:`symbolic_function` decorator.

    It returns a symbolic expression when any argument is a variable (so it composes in a query) and
    the directly computed value otherwise. Binding an existing function name to
    ``symbolic_callable_to_function(TheClass)`` lets a migration to the class form keep that name's call behaviour
    unchanged -- the logic moves into the class's :meth:`__call__` and the name just constructs it.
    """

    def call(**kwargs: Any) -> Any:
        result = symbolic_callable(**kwargs)
        return result() if isinstance(result, symbolic_callable) else result

    return call


@dataclass(kw_only=True, frozen=True)
class VerbalizationField:
    """
    One predicate field as ``_verbalization_fragment_`` sees it.

    It carries both the field's already-rendered (and source-linked) :attr:`fragment`
    and the raw :attr:`value` bound to it (a :class:`Literal`'s value unwrapped). A
    part-of-speech element takes whichever it needs — :class:`Noun` uses the fragment,
    :class:`OneOf` uses the value — so the author just passes ``fields[name]`` and the
    right thing happens, never an explicit accessor.
    """

    fragment: VerbalizationFragment
    """
    The field's rendered, source-linked fragment — what :class:`Noun` uses.
    """

    value: Any
    """
    The raw Python value bound to the field (a literal's value) — what :class:`OneOf`
    enumerates.
    """

    def as_fragment(self) -> VerbalizationFragment:
        """:return: the field's rendered fragment, so a :class:`VerbalizationField` is a clause constituent like
        the part-of-speech elements — ``clause(field)`` and ``Noun(field)`` both work.
        """
        return self.fragment


@dataclass(kw_only=True, frozen=True)
class RenderedFields(Mapping):
    """
    The arguments passed to :meth:`Verbalizable._verbalization_fragment_`.

    A mapping of *field name → :class:`VerbalizationField`*. Each ``fields["x"]``
    carries both the rendered fragment and the raw value, so it can be passed straight
    to a part-of-speech element — ``Noun`` takes the fragment, ``OneOf`` takes the value
    — without the author choosing between them.
    """

    fragments: Mapping[str, VerbalizationFragment]
    """
    The rendered fragment for each field, keyed by field name.
    """

    raw: Mapping[str, SymbolicExpression]
    """
    The raw child expression for each field, keyed by field name.
    """

    def __getitem__(self, field_name: str) -> VerbalizationField:
        raw = self.raw[field_name]
        value = raw._value_ if isinstance(raw, Literal) else raw
        return VerbalizationField(fragment=self.fragments[field_name], value=value)

    def __iter__(self) -> Iterator[str]:
        return iter(self.fragments)

    def __len__(self) -> int:
        return len(self.fragments)


@dataclass(kw_only=True, eq=False)
class Verbalizable(ABC):
    """
    A mixin for classes that want to add custom verbalization, such that when a query
    that is using them is verbalized, the final output text is more correct or
    intuitivie.
    """

    @classmethod
    @abstractmethod
    def _verbalization_fragment_(
        cls, *, fields: RenderedFields
    ) -> VerbalizationFragment:
        """
        Structured verbalization for this predicate — a required clause (no string
        fallback).

        Build the clause from the typed part-of-speech vocabulary
        (:func:`~…vocabulary.parts_of_speech.clause` with ``Noun`` / ``Verb`` / ``Copula`` /
        ``Prepositions`` / ``Adjective``), composing the already-rendered field fragments in *fields*
        (keyed by field name). State only the **affirmative, present-tense** form: a ``Verb`` is given
        as its lemma, and the realisation passes inflect it (*"work"* → *"works"*) and agree its
        number. Returning a typed clause rather than a string keeps the predicate composable — a
        wrapping ``Not`` negates it automatically (a verb with do-support, *"does not love"*; a copula
        with suppletion, *"is not reachable"*) and coreference still reduces the operands.

        ..note:: Abstract, so every concrete predicate must supply a clause; a missing implementation
            fails at (concrete) instantiation rather than only when the predicate is verbalized.

        Example::

            @dataclass(eq=False)
            class Loves(Predicate):
                person_1: Person
                person_2: Person

                @classmethod
                def _verbalization_fragment_(cls, fields):
                    return clause(Noun(fields["person_1"]), Verb("love"), Noun(fields["person_2"]))

        :param fields: The rendered fragment for each predicate field, keyed by field name.
        :return: The predicate's verbalization fragment.
        """


@dataclass(kw_only=True, eq=False)
class SymbolicCallable(Symbol, Verbalizable, HasBoundValue, ABC):
    """
    A user-defined, self-verbalizing symbolic operation.

    It is called with arguments, is represented as an :class:`InstantiatedVariable` in a
    query when any argument is symbolic, and renders itself through its required
    :meth:`Verbalizable._verbalization_fragment_`. :class:`Predicate` (a boolean
    operation) and :class:`SymbolicFunction` (a value operation) are its two concrete
    kinds, so the symbolic-construction machinery lives here once rather than being
    duplicated in each.
    """

    _cache_instances_: ClassVar[bool] = False
    """
    Instances are not cached -- they do not persist.
    """

    def __new__(cls, **kwargs: Any) -> SymbolicCallable | InstantiatedVariable:
        all_kwargs = CallSignature.from_callable(callee=cls).bind_by_name(
            arguments=CallArguments(keyword=kwargs)
        )
        if _any_argument_is_an_operand(all_kwargs):
            return InstantiatedVariable(
                _type_=cls._bound_value_type_,
                _factory_=cls,
                _kwargs_=all_kwargs,
            )
        return super().__new__(cls)

    @classproperty
    def _bound_value_type_(cls) -> type:
        """
        The type of the value :meth:`_bound_value_` contributes to a query result, the
        class itself by default.
        """
        return cls

    @classmethod
    def _construct_normally_(cls, **kwargs) -> SymbolicCallable:
        """
        Construct a concrete instance directly, bypassing the symbolic ``__new__``
        redirect.

        Normally, calling ``cls(**kwargs)`` when any kwarg is a :class:`Selectable` redirects
        construction to an :class:`~krrood.entity_query_language.core.variable.InstantiatedVariable`
        so the call can be represented as a symbolic expression in a query graph.  During evaluation,
        however, the bound values themselves may be :class:`Selectable` objects (e.g. in a
        meta-query that reasons about EQL nodes).  In that case the redirect is wrong — we want the
        real instance so its :meth:`__call__` can be evaluated immediately.

        :meth:`_construct_normally_` is the escape hatch for that situation.  It calls
        ``object.__new__`` directly (skipping ``__new__`` entirely) and then ``__init__``, so the
        caller always receives a fully initialised concrete instance regardless of what the kwargs
        contain.
        """
        instance = object.__new__(cls)
        instance.__init__(**kwargs)
        return instance

    @classmethod
    def _bound_value_(cls, **kwargs) -> Any:
        """:return: the value this operation contributes to a query result when its arguments have
        concrete values -- the constructed instance itself by default (a :class:`Predicate`'s truth is
        then read from that instance). A value operation overrides this to its COMPUTED value.

        ..note:: This is the class-form counterpart of calling a ``@symbolic_function``: for a function
            the query binds ``function(**values)``; for a callable class it binds this.
        """
        return cls._construct_normally_(**kwargs)

    @abstractmethod
    def __call__(self) -> Any:
        """
        Evaluate the operation for the supplied values.
        """

    @classmethod
    def _example_operand_values_(cls) -> dict[str, Any]:
        """
        A literal example value for each field that is never bound to a symbolic operand
        in real usage -- only ever a literal (e.g. ``HasType.types_``, since
        ``isinstance`` needs a concrete type at evaluation time). Consulted only when
        generating or verifying a committed verbalization result, never during ordinary
        rendering.

        :return: The example value to substitute for each such field, keyed by field
            name. Empty by default.
        """
        return {}


@dataclass(kw_only=True, eq=False)
class Predicate(SymbolicCallable, ABC):
    """
    The super predicate class that represents a filtration operation or asserts a
    relation.
    """

    @abstractmethod
    def __call__(self) -> bool:
        """
        Evaluate the predicate for the supplied values.
        """

    def __bool__(self) -> bool:
        """
        Bool casting a predicate evaluates it, once per evaluation of a query.
        """
        truth = EvaluationContext.current_value_of_term(
            term=CallTerm.from_call(callee=self.__call__, arguments=CallArguments())
        )
        return bool(truth.value)


@dataclass(kw_only=True, eq=False)
class SymbolicFunction(SymbolicCallable, ABC):
    """
    A user-defined operation that computes a value, with its own verbalization.

    Like :class:`Predicate` it is a self-verbalizing symbolic callable, but its :meth:`__call__`
    returns a value (not a truth value), so its :meth:`Verbalizable._verbalization_fragment_` names
    that value as a noun phrase rather than a clause. When the class name itself reads as the value
    (``Length`` → *"the length of a list"*), the fragment is a one-liner over
    :meth:`~…vocabulary.parts_of_speech.FunctionVerbalizationTemplates.possessive` read off ``cls.__name__``.
    """

    @classmethod
    def _bound_value_(cls, **kwargs) -> Any:
        """:return: the COMPUTED value -- a value operation is constructed AND called, so a query binds
        what it computes (exactly as a ``@symbolic_function`` is called), not the instance.
        """
        return cls._construct_normally_(**kwargs)()

    @classproperty
    def _bound_value_type_(cls) -> type:
        """
        The return type of :meth:`__call__`.

        :raises ResultTypeCannotBeDetermined: If :meth:`__call__`'s return annotation
            names no type.
        """
        return_type = InstantiatedVariable._type_built_by_(factory=cls.__call__)
        if return_type is None:
            raise ResultTypeCannotBeDetermined(factory=cls.__call__)
        return return_type

    @abstractmethod
    def __call__(self) -> Any:
        """
        Compute the value for the supplied arguments.
        """


SubjectType = TypeVar("SubjectType")
"""
The type of what a :class:`Triple` relates to its object.
"""

ObjectType = TypeVar("ObjectType")
"""
The type of what a :class:`Triple` relates its subject to.
"""


@dataclass(kw_only=True, eq=False)
class Triple(Predicate, Generic[SubjectType, ObjectType], SubClassSafeGeneric):
    """
    A Triple is a type predicate that represents a relation between two entities.

    To know if your predicate is a Triple or not ask yourself can I say
    "subject" "predicate_name" "object" and it makes sense? if so then
    yes. Check the verbalization function below as a reference.

    A Triple binds the types it relates as its parameters, e.g. ``Triple[Body, Body]``.
    """

    @property
    @abstractmethod
    def subject(self) -> SubjectType:
        """
        The subject of the predicate.
        """

    @property
    @abstractmethod
    def object(self) -> ObjectType:
        """
        The object of the predicate.
        """

    @classmethod
    def from_subject_object(cls, *, subject: SubjectType, object_: ObjectType) -> Self:
        """
        Build this relation between a subject and an object, whatever order its fields
        are declared in.

        :param subject: What the relation relates to the object.
        :param object_: What the relation relates the subject to.
        :return: The relation, symbolic when either of them is.
        """
        return cls(
            **{
                cls.subject_field_name(): subject,
                cls.object_field_name(): object_,
            }
        )

    @classmethod
    def subject_field_name(cls) -> str:
        """
        :return: The name of the field :attr:`subject` reads.
        """
        return get_accessed_attribute_name_in_return_statement_of_property(
            cls.subject, cls
        )

    @classmethod
    def object_field_name(cls) -> str:
        """
        :return: The name of the field :attr:`object` reads.
        """
        return get_accessed_attribute_name_in_return_statement_of_property(
            cls.object, cls
        )

    @classmethod
    def _verbalization_fragment_(
        cls, *, fields: Mapping[str, VerbalizationFragment]
    ) -> VerbalizationFragment:
        """
        Verbalization of a Triple is a subject - verb-phrase - object, where the verb phrase is read
        off the class name (``ConnectsTo`` → *"connects to"*). The leading word is a :class:`VerbForm`,
        so a wrapping ``Not`` negates with do-support (*"does not connect to"*).
        """
        # Imported locally: the verbalization layer depends on the core predicate types, so a
        # module-level import here would close an import cycle.
        from krrood.entity_query_language.verbalization.fragments.base import (
            WordFragment,
        )
        from krrood.entity_query_language.verbalization.vocabulary.parts_of_speech import (
            clause,
            Noun,
            VerbForm,
        )

        words = camel_case_to_words(cls.__name__).split()
        particles = [WordFragment(text=word) for word in words[1:]]
        return clause(
            Noun(content=fields[cls.subject_field_name()]),
            VerbForm(form=words[0]),
            *particles,
            Noun(content=fields[cls.object_field_name()]),
        )


@dataclass(kw_only=True, eq=False)
class HasType(Triple[Any, Type]):
    """
    Represents a predicate to check if a given variable is an instance of a specified
    type.

    This class is used to evaluate whether the domain value belongs to a given type by
    leveraging Python's built-in `isinstance` functionality. It provides methods to
    retrieve the domain and range values and perform direct checks.
    """

    variable: Any
    """
    The variable whose type is being checked.
    """

    types_: type
    """
    The type or tuple of types against which the `variable` is validated.
    """

    def __call__(self) -> bool:
        return isinstance(self.variable, self.types_)

    @property
    def subject(self):
        return self.variable

    @property
    def object(self) -> Any:
        return self.types_

    @classmethod
    def _verbalization_fragment_(
        cls, *, fields: Mapping[str, VerbalizationFragment]
    ) -> VerbalizationFragment:
        # Imported locally to avoid the core → verbalization import cycle (see :class:`Triple`).
        from krrood.entity_query_language.verbalization.vocabulary.english import (
            Prepositions,
        )
        from krrood.entity_query_language.verbalization.vocabulary.parts_of_speech import (
            clause,
            Copula,
            Noun,
            DisjunctivePhrase,
        )

        # "<variable> is of type A, B, or C" -- the admissible types are said DISJUNCTIVELY
        # (``isinstance`` over a tuple holds for ANY one of them, so "and" would claim an impossible
        # conjunction). The listing is the vocabulary's :class:`DisjunctivePhrase` element, not a
        # bespoke tail; "type" is a bare noun ("of type", not "of a type").
        return clause(
            Noun(content=fields["variable"]),
            Copula(),
            Prepositions.OF,
            Noun.bare(head="type"),
            DisjunctivePhrase(members=fields["types_"]),
        )

    @classmethod
    def _example_operand_values_(cls) -> dict[str, Any]:
        return {"types_": int}


@dataclass(kw_only=True, eq=False)
class HasTypes(HasType):
    """
    Represents a specialized data structure holding multiple types.

    This class is a data container designed to store and manage a tuple of types. It
    inherits from the `HasType` class and extends its functionality to handle multiple
    types efficiently. The primary goal of this class is to allow structured
    representation and access to a collection of type information with equality
    comparison explicitly disabled.
    """

    types_: tuple[type, ...]
    """
    A tuple containing Type objects that are associated with this instance.
    """

    @classmethod
    def _example_operand_values_(cls) -> dict[str, Any]:
        return {"types_": (int, str)}


@dataclass(kw_only=True, eq=False)
class Length(SymbolicFunction):
    """
    The number of items in an iterable, as a value operation.

    Reads as the name-based noun phrase *"the length of <iterable>"*.
    """

    iterable: Sized
    """
    The iterable whose length is computed.
    """

    def __call__(self) -> int:
        return len(self.iterable)

    @classmethod
    def _verbalization_fragment_(
        cls, *, fields: RenderedFields
    ) -> VerbalizationFragment:
        # Imported locally to avoid the core -> verbalization import cycle (as Triple does).
        from krrood.entity_query_language.verbalization.vocabulary.parts_of_speech import (
            FunctionVerbalizationTemplates,
        )

        return FunctionVerbalizationTemplates.possessive(
            *fields.values(), function_class=cls
        )


length = symbolic_callable_to_function(Length)
"""
Backward-compatible functional form of :class:`Length` (keeps the ``length(iterable)``
call).
"""


def _any_argument_is_an_operand(arguments: dict[str, Any]) -> bool:
    """
    :param arguments: The arguments of a call, by parameter name.
    :return: Whether any of *arguments* stands for an expression, such as a variable or
        a match, so that the call has to be built as an expression instead of computed.
    """
    return any(isinstance(argument, Operand) for argument in arguments.values())


@dataclass(kw_only=True, eq=False)
class Is(Predicate):
    """
    Predicate asserting that two operands refer to the same object in memory.
    """

    first_entity: Any
    """
    The first entity.
    """

    second_entity: Any
    """
    The second entity.
    """

    def __call__(self) -> bool:
        return self.first_entity is self.second_entity

    @classmethod
    def _verbalization_fragment_(
        cls, *, fields: RenderedFields
    ) -> VerbalizationFragment:
        """:return: the clause *"<first_entity> is the same object as <second_entity>"* — the two
        operands hold when they are the same object in memory."""
        # Imported locally to avoid the core -> verbalization import cycle (as Triple does).
        from krrood.entity_query_language.verbalization.vocabulary.english import (
            Prepositions,
        )
        from krrood.entity_query_language.verbalization.vocabulary.parts_of_speech import (
            clause,
            Copula,
            Noun,
        )

        return clause(
            Noun(content=fields["first_entity"]),
            Copula(),
            Noun.the(head="same object"),
            Prepositions.AS,
            Noun(content=fields["second_entity"]),
        )
