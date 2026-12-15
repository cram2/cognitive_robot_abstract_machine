"""
How :class:`~krrood.patterns.subclass_safe_generic.SubClassSafeGeneric` narrows the
fields of a class that binds its generic parameters, and reads the bound types back.
"""

import sys
from abc import ABCMeta
from dataclasses import fields, field as dataclass_field
import pytest
from dataclasses import fields, dataclass
from typing import (
    Union,
    TypeVar,
    Generic,
    List,
    Optional,
    Callable,
    Annotated,
    Dict,
    Tuple,
)

from typing_extensions import (
    get_type_hints,
    get_args,
    get_origin,
    TypeVarTuple,
    Unpack,
)

from krrood.entity_query_language.factories import variable_from
from krrood.exceptions import UnboundGenericParameter
from krrood.patterns.exceptions import DerivedGenericParameterConflictError
from krrood.patterns.interface import Interface
from krrood.patterns.classproperty import classproperty
from krrood.patterns.subclass_safe_generic import (
    DerivedGenericParameter,
    MemberTypeDerivedGenericParameter,
    SubClassSafeGeneric,
)
from krrood.utils import get_generic_type_parameters
from ..dataset.abstract_class_with_generic_subclass import (
    AbstractGoal,
    GoalWithNumericTarget,
)
from ..dataset.measurement_readings import (
    Length,
    LengthReading,
    MagnitudeType,
    Reading,
    UnitType,
)
from ..dataset.classes_with_generic import (
    FirstGeneric,
    SubClassGenericThatUpdatesGenericTypeToBuiltInType,
    SubClassGenericThatUpdatesGenericTypeToTypeDefinedInSameModule,
    SubClassGenericThatUpdatesGenericTypeToAnotherTypeVar,
    SubClassGenericThatUpdatesGenericTypeToTypeDefinedInImportedModuleOfThisLibrary,
    SubClassGenericThatRecreatesAField,
    SubClassGenericThatRecreatesAFieldWithAnotherVar,
    SubClassGenericThatRecreatesAFieldWithNonBuiltInType,
    TwoGenericContainerBoundToBuiltIns,
    CombinedClass,
    ComplexCombinedThreeGenericSubClassSafe,
    ExampleClass,
    ComplexCombinedThreeGenericSubClassSafeWithThirdTypes,
)


from dataclasses import dataclass

from typing_extensions import TypeVar

from krrood.class_diagrams.class_diagram import ClassDiagram
from krrood.patterns.interface import Interface
from krrood.patterns.subclass_safe_generic import SubClassSafeGeneric


def test_multi_generic_through_inheritance():

    T = TypeVar("T")
    U = TypeVar("U")

    @dataclass(kw_only=True)
    class A(Generic[T], SubClassSafeGeneric):
        a: T

    @dataclass(kw_only=True)
    class B(A[int]): ...

    @dataclass(kw_only=True)
    class C(B, Generic[U], SubClassSafeGeneric):
        b: U

    @dataclass(kw_only=True)
    class D(C[str]): ...

    class_diagram = ClassDiagram(classes=[A, B, C, D])
    D_wrapped = class_diagram.get_wrapped_class(clazz=D)
    for f in D_wrapped.fields:
        if f.name == "a":
            assert f.type_endpoint is int
        if f.name == "b":
            assert f.type_endpoint is str


def test_resolve_generic_type_same_class():
    _assert_generic_type_is_resolved(FirstGeneric)


def test_resolve_generic_type_subclass_with_built_in_type_as_generic_type():
    cls = SubClassGenericThatUpdatesGenericTypeToBuiltInType
    _assert_generic_type_is_resolved(cls)


def test_resolving_generic_type_preserves_field_kwargs():
    cls = SubClassGenericThatUpdatesGenericTypeToBuiltInType
    field_name = variable_from(cls).generic_attribute_using_generic._attribute_name_
    field_ = next(f for f in fields(cls) if f.name == field_name)
    assert field_.default_factory is list
    assert field_.kw_only


def test_resolving_generic_type_preserves_parent_field_kwargs():
    cls = FirstGeneric
    assert_field_kwargs_are_preserved_when_resolving_generic_type(cls, kw_only=True)


def test_recreated_field_with_built_in_type_is_preserved_when_resolving_generic_type():
    cls = SubClassGenericThatRecreatesAField
    assert_field_kwargs_are_preserved_when_resolving_generic_type(cls, kw_only=True)


def test_recreated_field_with_non_builtin_type_is_preserved_when_resolving_generic_type():
    cls = SubClassGenericThatRecreatesAFieldWithNonBuiltInType
    assert_field_kwargs_are_preserved_when_resolving_generic_type(cls, kw_only=True)


def test_recreated_field_with_var_type_is_preserved_when_resolving_generic_type():
    cls = SubClassGenericThatRecreatesAFieldWithAnotherVar
    assert_field_kwargs_are_preserved_when_resolving_generic_type(cls, kw_only=True)


def assert_field_kwargs_are_preserved_when_resolving_generic_type(cls, kw_only=False):
    field_name = variable_from(cls).generic_attribute_using_generic._attribute_name_
    field_ = next(f for f in fields(cls) if f.name == field_name)
    assert field_.default_factory is list
    assert field_.kw_only == kw_only
    evaluated_type = eval(field_.type, sys.modules[cls.__module__].__dict__)
    assert get_origin(evaluated_type) is list
    assert (
        get_args(evaluated_type)[0] is get_generic_type_parameters(cls, FirstGeneric)[0]
    )


def test_resolve_generic_type_subclass_with_type_defined_in_same_module_as_generic_type():
    cls = SubClassGenericThatUpdatesGenericTypeToTypeDefinedInSameModule
    _assert_generic_type_is_resolved(cls)


def test_resolve_generic_type_subclass_with_type_defined_in_imported_module_of_this_library():
    cls = (
        SubClassGenericThatUpdatesGenericTypeToTypeDefinedInImportedModuleOfThisLibrary
    )
    _assert_generic_type_is_resolved(cls)


def test_resolve_generic_type_subclass_with_new_type_var_as_generic_type():
    cls = SubClassGenericThatUpdatesGenericTypeToAnotherTypeVar
    _assert_generic_type_is_resolved(cls)


def test_resolve_two_generic_types_subclass_with_built_in_types():
    cls = TwoGenericContainerBoundToBuiltIns
    resolved_hints = get_type_hints(cls, include_extras=True)
    assert resolved_hints[variable_from(cls).first_attribute._attribute_name_] is int
    assert resolved_hints[variable_from(cls).second_attribute._attribute_name_] is str
    list_of_first = resolved_hints[variable_from(cls).list_of_first._attribute_name_]
    list_of_second = resolved_hints[variable_from(cls).list_of_second._attribute_name_]
    assert get_origin(list_of_first) is list and get_args(list_of_first)[0] is int
    assert get_origin(list_of_second) is list and get_args(list_of_second)[0] is str


def _assert_generic_type_is_resolved(cls):
    resolved_hints = get_type_hints(cls, include_extras=True)
    generic_type = get_generic_type_parameters(cls, FirstGeneric)[0]
    assert (
        resolved_hints[variable_from(cls).attribute_using_generic._attribute_name_]
        is generic_type
    )
    nested_generic_type = resolved_hints[
        variable_from(cls).generic_attribute_using_generic._attribute_name_
    ]
    assert (
        get_origin(nested_generic_type) is list
        and get_args(nested_generic_type)[0] is generic_type
    )


# ---------------------------------------------------------------------------
# Regression tests for field-pollution bugs in SubClassSafeGeneric
# ---------------------------------------------------------------------------


def test_update_field_kwargs_finds_field_via_full_mro_not_only_nearest_ancestor():
    """
    Regression – _update_field_kwargs field lookup must search the full MRO.

    Before the fix, the else-branch used fields(cls) which reads only the FIRST
    ancestor's __dataclass_fields__ via MRO lookup.  For a class like:

        class A:              # has field 'items' with default_factory=list
        class B(A): pass      # B.__dataclass_fields__ not in B.__dict__ yet
        class C(OtherBase, B[T]): pass   # OtherBase.__dataclass_fields__ is found first

    fields(C) before @dataclass runs returns OtherBase's fields, missing 'items'.
    _update_field_kwargs then hit the else/else path and:
      1. (old) created bare field() → MISSING default → required argument; or
      2. (with only `if non_type_kwargs:`) skipped the setattr but still wrote the
         annotation, so @dataclass created a required field anyway.

    The fix searches cls.__mro__[1:] __dataclass_fields__ directly.
    """
    from dataclasses import MISSING, Field as DField

    T_local = TypeVar("T_local")
    U_local = TypeVar("U_local")

    @dataclass(kw_only=True)
    class _Inner(Generic[T_local], SubClassSafeGeneric):
        inner_items: list = dataclass_field(default_factory=list, kw_only=True)

    @dataclass(kw_only=True)
    class _Unrelated:
        unrelated: int = 0

    # _Combo inherits from _Unrelated first, then _Inner[int].
    # Before @dataclass runs, fields(_Combo) returns _Unrelated.__dataclass_fields__
    # which doesn't contain 'inner_items'.  SubClassSafeGeneric must still find
    # it via the full MRO search.
    @dataclass(kw_only=True)
    class _Combo(_Unrelated, _Inner[int]):
        pass

    f = next(f for f in fields(_Combo) if f.name == "inner_items")
    assert f.default_factory is list, (
        "inner_items.default_factory was lost: _update_field_kwargs did not find "
        "the field via full MRO search and created a bare required field instead"
    )
    instance = _Combo()
    assert instance.inner_items == []


def test_subclass_safe_generic_type_resolution_failure_does_not_kill_class_definition():
    """
    Regression – SubClassSafeGeneric.__init_subclass__ robustness.

    If get_and_resolve_generic_type_hints_of_object_using_substitutions raises
    (e.g. due to a circular TYPE_CHECKING import), the class definition must still
    succeed.  Before the fix the exception propagated out of __init_subclass__ and
    killed the class entirely, causing an ImportError cascade.
    """
    from unittest.mock import patch

    T_local = TypeVar("T_local")

    @dataclass(kw_only=True)
    class _Storage(Generic[T_local], SubClassSafeGeneric):
        items: list = dataclass_field(default_factory=list, kw_only=True)
        required: T_local = dataclass_field(kw_only=True)

    target = (
        "krrood.patterns.subclass_safe_generic"
        ".get_and_resolve_generic_type_hints_of_object_using_substitutions"
    )
    with patch(target, side_effect=ImportError("simulated circular-import failure")):

        @dataclass(kw_only=True)
        class _IntStorage(_Storage[int]):
            pass

    # Class must have been defined despite the resolution failure.
    assert _IntStorage is not None
    # Fields from the parent must still be intact with their original defaults.
    items_field = next(f for f in fields(_IntStorage) if f.name == "items")
    assert items_field.default_factory is list, (
        "items.default_factory was lost after type-resolution failure"
    )
    instance = _IntStorage(required=1)
    assert instance.items == []


def test_subclass_safe_generic_propagates_non_transient_resolution_errors():
    """
    A failure that is not a transient import/resolution error is a genuine fault and
    must surface, not be swallowed by ``__init_subclass__``.
    """
    from unittest.mock import patch

    T_local = TypeVar("T_local")

    @dataclass(kw_only=True)
    class _Storage(Generic[T_local], SubClassSafeGeneric):
        required: T_local = dataclass_field(kw_only=True)

    target = (
        "krrood.patterns.subclass_safe_generic"
        ".get_and_resolve_generic_type_hints_of_object_using_substitutions"
    )
    with patch(target, side_effect=ValueError("genuine bug")):
        with pytest.raises(ValueError):

            @dataclass(kw_only=True)
            class _IntStorage(_Storage[int]):
                pass


def test_subclass_safe_generic_flags_a_lost_concrete_binding():
    """
    A substitution that maps a type variable to a concrete type is reported as a lost
    binding, which is the case worth surfacing when resolution fails.
    """
    T_local = TypeVar("T_local")

    assert (
        SubClassSafeGeneric._substitutions_bind_a_concrete_type(
            substitutions={T_local: int}
        )
        is True
    )


def test_subclass_safe_generic_does_not_flag_a_typevar_only_rename():
    """
    A substitution that only renames a type variable (or is empty) is a no-op, not a
    lost binding.
    """
    T_local = TypeVar("T_local")
    Renamed = TypeVar("Renamed")

    assert (
        SubClassSafeGeneric._substitutions_bind_a_concrete_type(
            substitutions={T_local: Renamed}
        )
        is False
    )
    assert (
        SubClassSafeGeneric._substitutions_bind_a_concrete_type(substitutions={})
        is False
    )


def test_subclass_safe_generic_inherited_default_factory_survives_type_update():
    """
    Regression – SubClassSafeGeneric type update must not strip default_factory.

    When the type of an inherited field that has default_factory is updated via
    _update_field_kwargs (else-branch, field_ is a copy), the copy must retain
    default_factory so the field remains optional in the child class __init__.
    """
    T_local = TypeVar("T_local")

    @dataclass(kw_only=True)
    class _Container(Generic[T_local], SubClassSafeGeneric):
        objects: list = dataclass_field(default_factory=list, kw_only=True)
        key: T_local = dataclass_field(kw_only=True)

    @dataclass(kw_only=True)
    class _IntContainer(_Container[int]):
        pass

    objects_field = next(f for f in fields(_IntContainer) if f.name == "objects")
    assert objects_field.default_factory is list, (
        "default_factory was dropped from 'objects' when SubClassSafeGeneric "
        "updated its type — field became required"
    )
    # Must be constructible without passing objects
    instance = _IntContainer(key=42)
    assert instance.objects == []


def test_combined_class_with_generic_subclass_safe_generic_inheritance_second_doesnt_die_from_missing_type_and_is_still_updated():
    cls = CombinedClass
    resolved_hints = get_type_hints(cls, include_extras=True)
    field_name = "generic_list"
    assert resolved_hints[field_name] == list[str]

    field_ = next(f for f in fields(cls) if f.name == field_name)
    assert field_.type == list[str]


def test_ComplexCombinedThreeGenericSubClassSafe():
    cls = ComplexCombinedThreeGenericSubClassSafe
    resolved_hints = get_type_hints(cls, include_extras=True)
    assert resolved_hints["combined_three_generic_first_argument"] == ExampleClass
    assert resolved_hints["combined_three_generic_second_argument"] == CombinedClass
    assert (
        resolved_hints["one_generic_first_argument"]
        == Union[ExampleClass, CombinedClass]
    )


def test_ComplexCombinedThreeGenericSubClassSafeWithThirdTypes():
    cls = ComplexCombinedThreeGenericSubClassSafeWithThirdTypes
    resolved_hints = get_type_hints(cls, include_extras=True)
    assert resolved_hints["combined_three_generic_first_argument"] == ExampleClass
    assert resolved_hints["combined_three_generic_second_argument"] == CombinedClass
    assert resolved_hints["one_generic_first_argument"] == int


T = TypeVar("T")
T2 = TypeVar("T2")
U = TypeVar("U")
V = TypeVar("V")


def test_multiple_generic_parameters_specialization():
    """
    Test that when a base has multiple generic parameters and some are specialized with
    concrete types while others stay generic, all are correctly handled.

    The current implementation using u_roots[0] and zip(unique_bases, specialized_types)
    is expected to fail here because it only maps the first parameter of the first base.
    """

    @dataclass(kw_only=True)
    class MultiBase(Generic[T, T2], SubClassSafeGeneric):
        attr1: T
        attr2: T2

    @dataclass(kw_only=True)
    class Intermediate(Generic[U], MultiBase[U, int]):
        pass

    @dataclass(kw_only=True)
    class Final(Intermediate[str]):
        pass

    field_dict = {f.name: f for f in fields(Final)}
    assert field_dict["attr1"].type == str
    assert field_dict["attr2"].type == int


def test_deep_inheritance_substitution():
    """
    Test that substitutions are correctly propagated through deep inheritance.
    """

    @dataclass(kw_only=True)
    class Base(Generic[T], SubClassSafeGeneric):
        attr: T

    @dataclass(kw_only=True)
    class Intermediate(Generic[U], Base[U]):
        pass

    @dataclass(kw_only=True)
    class Final(Intermediate[int]):
        pass

    field_dict = {f.name: f for f in fields(Final)}
    assert field_dict["attr"].type == int


def test_transitive_resolution_complex():
    """
    Test that transitive resolution works for complex types like List[T].

    If T -> U and U -> int, then List[T] should become List[int].
    """

    @dataclass(kw_only=True)
    class Base(Generic[T], SubClassSafeGeneric):
        attr: List[T]

    @dataclass(kw_only=True)
    class Intermediate(Generic[U], Base[U]):
        pass

    @dataclass(kw_only=True)
    class Final(Intermediate[int]):
        pass

    fields_by_name = {field.name: field for field in fields(Final)}
    assert fields_by_name["attr"].type == List[int]


W = TypeVar("W")


def test_multiple_generic_bases_map_failure():
    """
    Test that multiple generic bases are correctly reconstructed in the substitution
    map.

    The current zip-based implementation is expected to fail.
    """
    from krrood.utils import ensure_hashable

    @dataclass(kw_only=True)
    class Base1(Generic[T, T2], SubClassSafeGeneric):
        pass

    @dataclass(kw_only=True)
    class Base2(Generic[V], SubClassSafeGeneric):
        pass

    @dataclass(kw_only=True)
    class Combined(Generic[U, W], Base1[U, int], Base2[W]):
        pass

    @dataclass(kw_only=True)
    class Final(Combined[str, bool]):
        pass

    substitutions = Final._get_generic_type_substitutions()

    # T2 should be mapped to int (via Combined)
    assert substitutions.get(ensure_hashable(T2)) == int
    # V should be mapped to W and then to bool, so resolved V should be bool
    # We use substitutions.get because it might be missing or wrongly mapped

    # In a perfect world, we should be able to resolve V to bool through the chain V -> W -> bool
    from krrood.class_diagrams.utils import resolve_type

    result = resolve_type(V, substitutions)
    assert result.resolved_type == bool


def test_transitive_map_failure():
    """
    Test that the substitution map itself is not transitively resolved.

    If T -> U and U -> int, resolving List[T] should give List[int].
    """

    @dataclass(kw_only=True)
    class Base(Generic[T], SubClassSafeGeneric):
        pass

    @dataclass(kw_only=True)
    class Intermediate(Generic[U], Base[U]):
        pass

    @dataclass(kw_only=True)
    class Final(Intermediate[int]):
        pass

    substitutions = Final._get_generic_type_substitutions()
    from krrood.class_diagrams.utils import resolve_type

    result = resolve_type(List[T], substitutions)
    assert result.resolved_type == List[int]


@pytest.mark.parametrize(
    "type_hint, expected_resolved",
    [
        (Union[T, U], Union[int, str]),
        ("float | T", float | int),
        (Optional[U], Optional[str]),
        (Callable[[T], U], Callable[[int], str]),
        (Annotated[V, "metadata"], Annotated[float, "metadata"]),
        (List[Union[T, Dict[str, U]]], List[Union[int, Dict[str, str]]]),
    ],
)
def test_complex_type_resolution(type_hint, expected_resolved):
    """
    Test that complex types are correctly resolved when bound in a subclass.
    """

    @dataclass(kw_only=True)
    class Base(Generic[T, U, V], SubClassSafeGeneric):
        attribute: type_hint

    @dataclass(kw_only=True)
    class Final(Base[int, str, float]):
        pass

    fields_by_name = {field.name: field for field in fields(Final)}
    assert fields_by_name["attribute"].type == expected_resolved


def test_circular_reference_resolution():
    """
    Test that circular references in type substitutions are handled without infinite
    recursion.
    """
    T_local = TypeVar("T_local")
    U_local = TypeVar("U_local")

    # Direct cycle: T -> U, U -> T
    substitutions = {T_local: U_local, U_local: T_local}
    resolved = SubClassSafeGeneric._resolve_substitutions_transitively(
        substitutions=substitutions
    )
    assert resolved[T_local] in {T_local, U_local}
    assert resolved[U_local] in {T_local, U_local}

    # Indirect cycle: T -> List[U], U -> T
    substitutions = {T_local: List[U_local], U_local: T_local}
    resolved = SubClassSafeGeneric._resolve_substitutions_transitively(
        substitutions=substitutions
    )
    assert resolved[T_local] is not None
    assert resolved[U_local] is not None


Ts = TypeVarTuple("Ts")


def test_typevartuple_basic_substitution():
    """
    Test that TypeVarTuple is correctly substituted when bound in a subclass.
    """

    @dataclass(kw_only=True)
    class Base(Generic[Unpack[Ts]], SubClassSafeGeneric):
        attribute: Tuple[Unpack[Ts]]

    @dataclass(kw_only=True)
    class Final(Base[int, str]):
        pass

    fields_by_name = {field.name: field for field in fields(Final)}
    assert fields_by_name["attribute"].type == Tuple[int, str]


def test_typevartuple_mixed_with_typevar():
    """
    Test that TypeVarTuple mixed with normal TypeVar is correctly substituted.
    """

    @dataclass(kw_only=True)
    class Base(Generic[T, Unpack[Ts]], SubClassSafeGeneric):
        attribute: Tuple[T, Unpack[Ts]]

    @dataclass(kw_only=True)
    class Final(Base[float, int, str]):
        pass

    fields_by_name = {field.name: field for field in fields(Final)}
    assert fields_by_name["attribute"].type == Tuple[float, int, str]


def test_typevartuple_multiple_subclasses():
    """
    Test that TypeVarTuple resolution works through multiple levels of inheritance.
    """

    @dataclass(kw_only=True)
    class Base(Generic[Unpack[Ts]], SubClassSafeGeneric):
        attribute: Tuple[Unpack[Ts]]

    @dataclass(kw_only=True)
    class Intermediate(Generic[T, Unpack[Ts]], Base[Unpack[Ts]]):
        other: T

    @dataclass(kw_only=True)
    class Final(Intermediate[bool, int, str]):
        pass

    fields_by_name = {field.name: field for field in fields(Final)}
    assert fields_by_name["attribute"].type == Tuple[int, str]
    assert fields_by_name["other"].type == bool


def test_typevartuple_unpack_in_different_positions():
    """
    Test Unpack[Ts] in different positions within a Tuple or other generic.
    """

    @dataclass(kw_only=True)
    class Base(Generic[Unpack[Ts]], SubClassSafeGeneric):
        attribute: Tuple[int, Unpack[Ts], float]

    @dataclass(kw_only=True)
    class Final(Base[str, bool]):
        pass

    fields_by_name = {field.name: field for field in fields(Final)}
    # Expected: Tuple[int, str, bool, float]
    assert fields_by_name["attribute"].type == Tuple[int, str, bool, float]


def test_typevartuple_at_start():
    """
    Test TypeVarTuple at the start of Generic declaration.
    """

    @dataclass(kw_only=True)
    class Base(Generic[Unpack[Ts], T], SubClassSafeGeneric):
        first: Tuple[Unpack[Ts]]
        last: T

    @dataclass(kw_only=True)
    class Final(Base[int, str, float]):
        pass

    fields_by_name = {field.name: field for field in fields(Final)}
    assert fields_by_name["first"].type == Tuple[int, str]
    assert fields_by_name["last"].type == float


def test_typevartuple_in_middle():
    """
    Test TypeVarTuple in the middle of Generic declaration.
    """

    @dataclass(kw_only=True)
    class Base(Generic[T, Unpack[Ts], U], SubClassSafeGeneric):
        first: T
        middle: Tuple[Unpack[Ts]]
        last: U

    @dataclass(kw_only=True)
    class Final(Base[int, str, float, bool]):
        pass

    fields_by_name = {field.name: field for field in fields(Final)}
    assert fields_by_name["first"].type == int
    assert fields_by_name["middle"].type == Tuple[str, float]
    assert fields_by_name["last"].type == bool


def test_typevartuple_empty_middle():
    """
    Test TypeVarTuple in the middle with empty arguments for it.
    """

    @dataclass(kw_only=True)
    class Base(Generic[T, Unpack[Ts], U], SubClassSafeGeneric):
        first: T
        middle: Tuple[Unpack[Ts]]
        last: U

    @dataclass(kw_only=True)
    class Final(Base[int, bool]):
        pass

    fields_by_name = {field.name: field for field in fields(Final)}
    assert fields_by_name["first"].type == int
    assert fields_by_name["middle"].type == Tuple[()]
    assert fields_by_name["last"].type == bool


def test_typevartuple_multiple_usage_in_fields():
    """
    Test that TypeVarTuple can be used in multiple fields.
    """

    @dataclass(kw_only=True)
    class Base(Generic[Unpack[Ts]], SubClassSafeGeneric):
        first: Tuple[Unpack[Ts]]
        second: List[Tuple[Unpack[Ts]]]

    @dataclass(kw_only=True)
    class Final(Base[int, str]):
        pass

    fields_by_name = {field.name: field for field in fields(Final)}
    assert fields_by_name["first"].type == Tuple[int, str]
    assert fields_by_name["second"].type == List[Tuple[int, str]]


# %% reading back what a parameter is bound to


def test_a_parameter_an_intermediate_class_bound_is_read_back():
    """
    Each parameter is read back by name, so a class that binds its own parameter still
    reports what its bases bound theirs to.
    """
    ContentType = TypeVar("ContentType")
    LabelType = TypeVar("LabelType")

    @dataclass(kw_only=True)
    class Container(Generic[ContentType], SubClassSafeGeneric):
        content: ContentType

    @dataclass(kw_only=True)
    class LabelledContainer(Container[str], Generic[LabelType], SubClassSafeGeneric):
        label: LabelType

    @dataclass(kw_only=True)
    class CountingContainer(LabelledContainer[int]):
        pass

    assert CountingContainer.get_type_of_generic_parameter(parameter=ContentType) is str
    assert CountingContainer.get_type_of_generic_parameter(parameter=LabelType) is int


def test_a_parameter_nothing_bound_is_rejected():
    """
    A parameter no class in the chain bound to a concrete type is an error, rather than
    a silently wrong type.
    """
    ContentType = TypeVar("ContentType")

    @dataclass(kw_only=True)
    class Container(Generic[ContentType], SubClassSafeGeneric):
        content: ContentType

    with pytest.raises(UnboundGenericParameter):
        Container.get_type_of_generic_parameter(parameter=ContentType)


def test_a_parameter_only_renamed_by_a_subclass_is_rejected():
    """
    Passing a parameter on under another name binds nothing, so it is rejected like a
    parameter that was never bound.
    """
    ContentType = TypeVar("ContentType")
    OtherType = TypeVar("OtherType")

    @dataclass(kw_only=True)
    class Container(Generic[ContentType], SubClassSafeGeneric):
        content: ContentType

    @dataclass(kw_only=True)
    class RenamingContainer(
        Container[OtherType], Generic[OtherType], SubClassSafeGeneric
    ):
        pass

    with pytest.raises(UnboundGenericParameter):
        RenamingContainer.get_type_of_generic_parameter(parameter=ContentType)


def test_sibling_classes_each_read_back_their_own_binding():
    """
    Two subclasses binding the same parameter to different types each report their own
    type, however often either is asked.
    """
    ContentType = TypeVar("ContentType")

    @dataclass(kw_only=True)
    class Container(Generic[ContentType], SubClassSafeGeneric):
        content: ContentType

    @dataclass(kw_only=True)
    class TextContainer(Container[str]):
        pass

    @dataclass(kw_only=True)
    class NumberContainer(Container[int]):
        pass

    assert TextContainer.get_type_of_generic_parameter(parameter=ContentType) is str
    assert NumberContainer.get_type_of_generic_parameter(parameter=ContentType) is int
    assert TextContainer.get_type_of_generic_parameter(parameter=ContentType) is str


def test_a_bound_type_is_looked_up_once_per_class_and_parameter(monkeypatch):
    """
    Reading a binding again returns the type found the first time, without resolving the
    class's substitutions again.
    """
    ContentType = TypeVar("ContentType")

    @dataclass(kw_only=True)
    class Container(Generic[ContentType], SubClassSafeGeneric):
        content: ContentType

    @dataclass(kw_only=True)
    class TextContainer(Container[str]):
        pass

    first_lookup = TextContainer.get_type_of_generic_parameter(parameter=ContentType)
    monkeypatch.setattr(
        TextContainer,
        "_get_generic_type_substitutions",
        classmethod(lambda cls: {}),
    )

    assert (
        TextContainer.get_type_of_generic_parameter(parameter=ContentType)
        is first_lookup
    )


def test_a_class_reports_whether_it_binds_a_parameter():
    """
    Whether a parameter is bound is asked without reading the bound type, so a class in
    the middle of a chain can be told apart from one that binds everything.
    """
    ContentType = TypeVar("ContentType")
    OtherType = TypeVar("OtherType")

    @dataclass(kw_only=True)
    class Container(Generic[ContentType], SubClassSafeGeneric):
        """
        Holds content of a type left to its subclasses.
        """

        content: ContentType
        """
        What the container holds.
        """

    @dataclass(kw_only=True)
    class RenamingContainer(Container[OtherType], Generic[OtherType]):
        """
        Passes the content type on under another name, binding nothing.
        """

    @dataclass(kw_only=True)
    class TextContainer(Container[str]):
        """
        Holds text.
        """

    assert not Container.binds_generic_parameter(parameter=ContentType)
    assert not RenamingContainer.binds_generic_parameter(parameter=ContentType)
    assert TextContainer.binds_generic_parameter(parameter=ContentType)


# %% parameters read from the type another parameter is bound to


def test_a_derived_parameter_is_read_from_the_type_its_source_is_bound_to():
    """
    A class that binds only its source parameter reports the derived one as bound, to
    what the source type binds it to, and narrows the fields typed with it.
    """
    UnitType = TypeVar("UnitType")
    MeasurementType = TypeVar("MeasurementType")

    @dataclass(kw_only=True)
    class Measurement(Generic[UnitType], SubClassSafeGeneric):
        """
        A number in some unit.
        """

        unit: UnitType
        """
        The unit the number is given in.
        """

    @dataclass(kw_only=True)
    class Metres(Measurement[str]):
        """
        A length given in metres.
        """

    @dataclass(kw_only=True)
    class Reading(Generic[MeasurementType], SubClassSafeGeneric):
        """
        A measurement and the unit it was read in, which the measurement type fixes.
        """

        measurement: MeasurementType
        """
        The measurement read.
        """

        unit: UnitType
        """
        The unit the measurement was read in.
        """

        @classproperty
        def derived_generic_parameters(cls) -> tuple[DerivedGenericParameter, ...]:
            return (
                DerivedGenericParameter(parameter=UnitType, source=MeasurementType),
            )

    @dataclass(kw_only=True)
    class LengthReading(Reading[Metres]):
        """
        A reading of a length in metres.
        """

    assert not Reading.binds_generic_parameter(parameter=UnitType)
    assert LengthReading.get_type_of_generic_parameter(parameter=UnitType) is str
    assert {
        reading_field.name: reading_field.type
        for reading_field in fields(LengthReading)
    } == {"measurement": Metres, "unit": str}


def test_a_member_type_derived_parameter_is_read_from_a_class_that_is_not_generic():
    """
    A class that binds its source parameter to a class that is not generic reports the
    derived parameter as bound to the member type read from that class, and narrows the
    fields typed with it.
    """
    ContentType = TypeVar("ContentType")
    PackageType = TypeVar("PackageType")

    class Parcel:
        """
        A package that is not generic, whose contents are of its nested class.
        """

        class Content:
            """
            What a parcel holds.
            """

    @dataclass(kw_only=True)
    class Delivery(Generic[PackageType], SubClassSafeGeneric):
        """
        A delivered content, whose type the package type fixes.
        """

        content: ContentType
        """
        What was delivered.
        """

        @classproperty
        def derived_generic_parameters(cls) -> tuple[DerivedGenericParameter, ...]:
            return (
                MemberTypeDerivedGenericParameter(
                    parameter=ContentType,
                    source=PackageType,
                    member_type=lambda package: package.Content,
                ),
            )

    @dataclass(kw_only=True)
    class ParcelDelivery(Delivery[Parcel]):
        """
        A delivery of a parcel.
        """

    assert not Delivery.binds_generic_parameter(parameter=ContentType)
    assert (
        ParcelDelivery.get_type_of_generic_parameter(parameter=ContentType)
        is Parcel.Content
    )
    assert {
        delivery_field.name: delivery_field.type
        for delivery_field in fields(ParcelDelivery)
    } == {"content": Parcel.Content}


def test_a_derived_parameter_is_read_from_a_generic_class_given_type_arguments():
    """
    A source bound to a generic class given type arguments fixes what that class binds
    itself and what its type arguments give.
    """

    @dataclass(kw_only=True)
    class IntegerLengthReading(Reading[Length[int]]):
        """
        A reading of a length with an integer magnitude.
        """

    assert IntegerLengthReading.get_type_of_generic_parameter(parameter=UnitType) is str
    assert (
        IntegerLengthReading.get_type_of_generic_parameter(parameter=MagnitudeType)
        is int
    )
    assert {
        reading_field.name: reading_field.type
        for reading_field in fields(IntegerLengthReading)
    } == {"measurement": Length[int], "magnitude": int}


def test_a_derived_parameter_a_type_argument_leaves_open_is_bound_by_a_subclass():
    """
    A class whose source is a generic class given its own open type parameter binds
    what that class binds itself, and a subclass binding the parameter binds the rest.
    """

    @dataclass(kw_only=True)
    class IntegerLengthReading(LengthReading[int]):
        """
        A reading of a length with an integer magnitude.
        """

    assert LengthReading.get_type_of_generic_parameter(parameter=UnitType) is str
    assert not LengthReading.binds_generic_parameter(parameter=MagnitudeType)
    assert (
        IntegerLengthReading.get_type_of_generic_parameter(parameter=MagnitudeType)
        is int
    )


def test_a_derived_parameter_a_base_renames_binds_the_parameter_it_renames():
    """
    A class deriving the parameter its base renames another one to binds both, and
    narrows the fields typed with either.
    """
    UnitType = TypeVar("UnitType")
    LengthUnitType = TypeVar("LengthUnitType", bound=str)
    MeasurementType = TypeVar("MeasurementType")

    @dataclass(kw_only=True)
    class Measurement(Generic[UnitType], SubClassSafeGeneric):
        """
        A number in some unit.
        """

        unit: UnitType
        """
        The unit the number is given in.
        """

    @dataclass(kw_only=True)
    class Length(Measurement[LengthUnitType]):
        """
        A length, in a unit named by text.
        """

        unit_of_length: LengthUnitType
        """
        The unit of length the number is given in.
        """

    @dataclass(kw_only=True)
    class Metres(Length[str]):
        """
        A length given in metres.
        """

    @dataclass(kw_only=True)
    class LengthReading(Length, Generic[MeasurementType]):
        """
        A length whose unit the measurement type it was read as fixes.
        """

        @classproperty
        def derived_generic_parameters(cls) -> tuple[DerivedGenericParameter, ...]:
            return (
                DerivedGenericParameter(
                    parameter=LengthUnitType, source=MeasurementType
                ),
            )

    @dataclass(kw_only=True)
    class MetreReading(LengthReading[Metres]):
        """
        A length read in metres.
        """

    assert MetreReading.get_type_of_generic_parameter(parameter=UnitType) is str
    assert {
        reading_field.name: reading_field.type for reading_field in fields(MetreReading)
    } == {"unit": str, "unit_of_length": str}


def test_a_derived_parameter_binds_the_parameter_another_base_renames_it_to():
    """
    A class deriving a parameter that another of its bases renames binds the renamed
    parameter too, and narrows the fields typed with it.
    """
    UnitType = TypeVar("UnitType")
    LengthUnitType = TypeVar("LengthUnitType", bound=str)
    MeasurementType = TypeVar("MeasurementType")

    @dataclass(kw_only=True)
    class Measurement(Generic[UnitType], SubClassSafeGeneric):
        """
        A number in some unit.
        """

        unit: UnitType
        """
        The unit the number is given in.
        """

    @dataclass(kw_only=True)
    class Length(Measurement[LengthUnitType]):
        """
        A length, in a unit named by text.
        """

        unit_of_length: LengthUnitType
        """
        The unit of length the number is given in.
        """

    @dataclass(kw_only=True)
    class Metres(Measurement[str]):
        """
        A measurement given in metres.
        """

    @dataclass(kw_only=True)
    class Reading(Measurement, Generic[MeasurementType]):
        """
        A measurement whose unit the measurement type it was read as fixes.
        """

        @classproperty
        def derived_generic_parameters(cls) -> tuple[DerivedGenericParameter, ...]:
            return (
                DerivedGenericParameter(parameter=UnitType, source=MeasurementType),
            )

    @dataclass(kw_only=True)
    class MetreReading(Reading[Metres], Length):
        """
        A length read in metres.
        """

    assert MetreReading.get_type_of_generic_parameter(parameter=LengthUnitType) is str
    assert {
        reading_field.name: reading_field.type for reading_field in fields(MetreReading)
    } == {"unit": str, "unit_of_length": str}


def test_a_class_binding_a_derived_parameter_to_another_type_is_refused():
    """
    A class that binds a derived parameter through another base, to a type its source
    type contradicts, fails where it is defined.
    """
    UnitType = TypeVar("UnitType")
    MeasurementType = TypeVar("MeasurementType")

    @dataclass(kw_only=True)
    class Measurement(Generic[UnitType], SubClassSafeGeneric):
        """
        A number in some unit.
        """

        unit: UnitType
        """
        The unit the number is given in.
        """

    @dataclass(kw_only=True)
    class Metres(Measurement[str]):
        """
        A length given in metres.
        """

    @dataclass(kw_only=True)
    class Labelled(Generic[UnitType], SubClassSafeGeneric):
        """
        Something labelled with a unit of its own.
        """

        label: UnitType
        """
        The unit the label names.
        """

    @dataclass(kw_only=True)
    class Reading(Generic[MeasurementType], SubClassSafeGeneric):
        """
        A measurement, whose unit the measurement type fixes.
        """

        measurement: MeasurementType
        """
        The measurement read.
        """

        @classproperty
        def derived_generic_parameters(cls) -> tuple[DerivedGenericParameter, ...]:
            return (
                DerivedGenericParameter(parameter=UnitType, source=MeasurementType),
            )

    with pytest.raises(DerivedGenericParameterConflictError):

        @dataclass(kw_only=True)
        class MislabelledReading(Reading[Metres], Labelled[int]):
            """
            A reading in metres labelled with another unit.
            """


def test_the_derived_parameters_of_every_base_apply_together():
    """
    A class inheriting two bases that each derive a parameter from their own source
    reads both.
    """
    UnitType = TypeVar("UnitType")
    ScaleType = TypeVar("ScaleType")
    MeasurementType = TypeVar("MeasurementType")
    InstrumentType = TypeVar("InstrumentType")

    @dataclass(kw_only=True)
    class Measurement(Generic[UnitType], SubClassSafeGeneric):
        """
        A number in some unit.
        """

    @dataclass(kw_only=True)
    class Metres(Measurement[str]):
        """
        A length given in metres.
        """

    @dataclass(kw_only=True)
    class Instrument(Generic[ScaleType], SubClassSafeGeneric):
        """
        A device reading values off a scale.
        """

    @dataclass(kw_only=True)
    class Ruler(Instrument[int]):
        """
        An instrument with an integer scale.
        """

    @dataclass(kw_only=True)
    class Reading(Generic[MeasurementType], SubClassSafeGeneric):
        """
        A measurement, whose unit the measurement type fixes.
        """

        @classproperty
        def derived_generic_parameters(cls) -> tuple[DerivedGenericParameter, ...]:
            return (
                DerivedGenericParameter(parameter=UnitType, source=MeasurementType),
            )

    @dataclass(kw_only=True)
    class Recording(Generic[InstrumentType], SubClassSafeGeneric):
        """
        A record of an instrument, whose scale the instrument type fixes.
        """

        @classproperty
        def derived_generic_parameters(cls) -> tuple[DerivedGenericParameter, ...]:
            return (
                DerivedGenericParameter(parameter=ScaleType, source=InstrumentType),
            )

    @dataclass(kw_only=True)
    class RulerReading(Reading[Metres], Recording[Ruler]):
        """
        A length in metres read off a ruler.
        """

    assert RulerReading.get_type_of_generic_parameter(parameter=UnitType) is str
    assert RulerReading.get_type_of_generic_parameter(parameter=ScaleType) is int


def test_two_sources_fixing_a_parameter_to_unrelated_types_are_refused():
    """
    A class whose two bases derive one parameter from their sources fails where it is
    defined when the sources fix it to unrelated types.
    """
    UnitType = TypeVar("UnitType")
    MeasurementType = TypeVar("MeasurementType")
    LabelType = TypeVar("LabelType")

    @dataclass(kw_only=True)
    class Measurement(Generic[UnitType], SubClassSafeGeneric):
        """
        A number in some unit.
        """

    @dataclass(kw_only=True)
    class Metres(Measurement[str]):
        """
        A length given in metres.
        """

    @dataclass(kw_only=True)
    class Count(Measurement[int]):
        """
        A number of things.
        """

    @dataclass(kw_only=True)
    class Reading(Generic[MeasurementType], SubClassSafeGeneric):
        """
        A measurement, whose unit the measurement type fixes.
        """

        @classproperty
        def derived_generic_parameters(cls) -> tuple[DerivedGenericParameter, ...]:
            return (
                DerivedGenericParameter(parameter=UnitType, source=MeasurementType),
            )

    @dataclass(kw_only=True)
    class Label(Generic[LabelType], SubClassSafeGeneric):
        """
        A label naming the unit of the measurement it is given.
        """

        @classproperty
        def derived_generic_parameters(cls) -> tuple[DerivedGenericParameter, ...]:
            return (DerivedGenericParameter(parameter=UnitType, source=LabelType),)

    with pytest.raises(DerivedGenericParameterConflictError):

        @dataclass(kw_only=True)
        class MislabelledReading(Reading[Metres], Label[Count]):
            """
            A reading in metres labelled with the unit of a count.
            """


# %% attributes an interface declares


def test_an_attribute_an_interface_declares_is_not_made_a_field():
    """
    A subclass that computes an attribute its interface declares keeps it a property
    when a further subclass binds the parameter.
    """
    CornerType = TypeVar("CornerType")

    class Region(Generic[CornerType], SubClassSafeGeneric, Interface):
        lower: CornerType

    @dataclass(kw_only=True)
    class ShiftedRegion(Region[CornerType]):
        @property
        def lower(self) -> CornerType:
            return self.offset

    @dataclass(kw_only=True)
    class IntegerShiftedRegion(ShiftedRegion[int]):
        offset: int

    shift = 3
    assert [region_field.name for region_field in fields(IntegerShiftedRegion)] == [
        "offset"
    ]
    assert IntegerShiftedRegion(offset=shift).lower == shift


def test_a_field_redeclaring_an_interface_attribute_is_narrowed():
    CornerType = TypeVar("CornerType")

    class Region(Generic[CornerType], SubClassSafeGeneric, Interface):
        lower: CornerType

    @dataclass(kw_only=True)
    class StoredRegion(Region[CornerType]):
        lower: CornerType

    @dataclass(kw_only=True)
    class IntegerStoredRegion(StoredRegion[int]): ...

    [lower_field] = fields(IntegerStoredRegion)
    assert lower_field.type is int


# %% identity of classes that keep identity comparison


def test_a_subclass_compared_by_identity_is_not_equal_to_another_instance():
    assert CombinedClass() != CombinedClass()


def test_a_subclass_compared_by_identity_is_hashable():
    instance = CombinedClass()

    assert instance in {instance}


# %% metaclass that carries annotations of its own


class MetaclassWithAnnotations(ABCMeta):
    """
    A metaclass whose own ``__annotations__`` exist, as they do on :class:`abc.ABCMeta`
    once anything has read them.
    """


def test_narrowing_a_field_of_a_class_without_annotations_keeps_the_base_unchanged():
    T = TypeVar("T")
    MetaclassWithAnnotations.__annotations__

    @dataclass(kw_only=True)
    class Container(
        Generic[T], SubClassSafeGeneric, metaclass=MetaclassWithAnnotations
    ):
        content: T

    @dataclass(kw_only=True)
    class IntegerContainer(Container[int]): ...

    [content_field] = fields(IntegerContainer)
    assert content_field.type is int
    assert Container.__annotations__ == {"content": T}


# %% abstract bases of a class binding a generic mixin


def test_an_abstract_base_stays_a_subclass_of_itself():
    """
    Creating :class:`GoalWithNumericTarget` leaves the subclass check of its abstract
    first base intact, which the ABC caches of that base would otherwise remember wrong.
    """
    assert issubclass(AbstractGoal, AbstractGoal)


def test_an_abstract_base_still_knows_its_generic_subclass():
    assert issubclass(GoalWithNumericTarget, AbstractGoal)
