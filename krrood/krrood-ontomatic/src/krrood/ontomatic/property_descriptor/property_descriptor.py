"""
Descriptors that manage the fields relating symbols and keep the relations in the symbol graph.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field, fields
from functools import cached_property, lru_cache

from types import ModuleType

from typing_extensions import (
    TYPE_CHECKING,
    ClassVar,
    Any,
    Iterable,
    Iterator,
    Dict,
    List,
    Self,
)

from krrood.ontomatic.property_descriptor.mixins import HasChainAxioms
from krrood.ontomatic.property_descriptor.monitored_container import (
    MonitoredContainer,
    monitored_type_map,
)
from krrood.ontomatic.property_descriptor.property_descriptor_relation import (
    PropertyDescriptorRelation,
)
from krrood.ontomatic.exceptions import (
    DescriptorNotDeclaredForDomain,
    RangeIsNotASymbol,
    UnMonitoredContainerTypeForDescriptor,
)
from krrood.class_diagrams.class_diagram import (
    WrappedClass,
    Association,
    AssociationThroughRoleTaker,
)
from krrood.class_diagrams.utils import classes_of_module
from krrood.class_diagrams.wrapped_field import WrappedField
from krrood.entity_query_language.core.variable import InstantiatedVariable
from krrood.entity_query_language.factories import variable
from krrood.entity_query_language.predicate import Predicate, RenderedFields, Symbol
from krrood.entity_query_language.verbalization.fragments.base import (
    VerbalizationFragment,
)
from krrood.entity_query_language.verbalization.vocabulary.parts_of_speech import (
    clause,
    Noun,
    Verb,
)
from krrood.ontomatic.anonymous_class import AnonymousClass, ClassifiedByAxiom
from krrood.code_generation.naming import to_snake_case
from krrood.patterns.role import Role
from krrood.symbol_graph.symbol_graph import (
    SymbolGraph,
)
from krrood.entity_query_language.utils import make_set
from krrood.patterns.caching import memoize
from krrood.patterns.dataclass_field_descriptor import DataclassFieldDescriptor
from krrood.utils import recursive_subclasses

if TYPE_CHECKING:
    from krrood.entity_query_language.core.mapped_variable import Attribute

SymbolType = type[Symbol]
"""
Type alias for symbol types.
"""
DomainRangeMap = Dict[SymbolType, SymbolType]
"""
Type alias for the domain-range map.
"""


@dataclass(kw_only=True, frozen=True)
class PropertyChain:
    """
    Properties whose statements follow each other, each starting where the previous one ends.
    """

    properties: tuple[type[PropertyDescriptor], ...]
    """
    The descriptor classes of the chain, in order.
    """

    def positions_of(self, *, descriptor_class: type[PropertyDescriptor]) -> list[int]:
        """
        :return: The indices at which the descriptor class appears in the chain.
        """
        return [
            index
            for index, chain_descriptor_class in enumerate(self.properties)
            if chain_descriptor_class is descriptor_class
        ]


@dataclass(kw_only=True, frozen=True)
class PropertyChainPosition:
    """
    The place of a descriptor class in a property chain that implies another descriptor class.
    """

    implied_descriptor: type[PropertyDescriptor]
    """
    The descriptor class the chain implies.
    """
    chain: PropertyChain
    """
    The chain.
    """
    index: int
    """
    The index of the descriptor class in the chain.
    """

    @property
    def descriptors_before(self) -> tuple[type[PropertyDescriptor], ...]:
        """
        The descriptor classes of the chain that come before this position.
        """
        return self.chain.properties[: self.index]

    @property
    def descriptors_after(self) -> tuple[type[PropertyDescriptor], ...]:
        """
        The descriptor classes of the chain that come after this position.
        """
        return self.chain.properties[self.index + 1 :]


@dataclass(kw_only=True)
class PropertyDescriptor(Symbol, DataclassFieldDescriptor):
    """Descriptor managing a data class field while giving it metadata like superproperties,
    sub-properties, inverse, transitivity, ...etc.

    The descriptor injects a hidden dataclass-managed attribute (backing storage) into the owner class
    and collects domain and range types for introspection. Writing a value adds its relations to the symbol graph,
    and a container value is kept as a monitored container bound to its owner.

    The way this should be used is after defining your dataclasses you declare either in the same file or in a separate
    file the descriptors for each field that is considered a relation between two symbol types.

    Example:
        >>> from krrood.ontomatic.property_descriptor.mixins import HasInverseProperty
        >>> from dataclasses import dataclass
        >>> from krrood.ontomatic.property_descriptor.property_descriptor import PropertyDescriptor
        >>> @dataclass
        ... class Company(Symbol):
        ...     name: str
        ...     members: Set[Person] = field(default_factory=set)
        ...
        >>> @dataclass
        ... class Person(Symbol):
        ...     name: str
        ...     works_for: Set[Company] = field(default_factory=set)
        ...
        >>> @dataclass
        >>> class Member(PropertyDescriptor):
        ...     pass
        ...
        >>> @dataclass
        ... class MemberOf(PropertyDescriptor, HasInverseProperty):
        ...     @classmethod
        ...     def get_inverse(cls) -> Type[PropertyDescriptor]:
        ...         return Member
        ...
        >>> @dataclass
        >>> class WorksFor(MemberOf):
        ...     pass
        ...
        >>> Person.works_for = WorksFor(Person, "works_for")
        >>> Company.members = Member(Company, "members")
    """

    domain: SymbolType
    """
    The domain type for this descriptor instance.
    """
    field_name: str
    """
    The name of the field on the domain type that this descriptor instance manages.
    """
    wrapped_field: WrappedField = field(init=False)
    """
    The wrapped field instance that this descriptor instance manages.
    """
    domain_range_map: ClassVar[
        defaultdict[type[PropertyDescriptor], DomainRangeMap]
    ] = defaultdict(dict)
    """
    A mapping from descriptor class to the mapping from domain types to range types for that descriptor class.
    """
    all_domains: ClassVar[dict[type[PropertyDescriptor], set[SymbolType]]] = (
        defaultdict(set)
    )
    """
    A set of all domain types for this descriptor class.
    """
    all_ranges: ClassVar[dict[type[PropertyDescriptor], set[SymbolType]]] = defaultdict(
        set
    )
    """
    A set of all range types for this descriptor class.
    """

    @classmethod
    def declared_by(cls, *, domain_type: SymbolType) -> PropertyDescriptor | None:
        """
        :param domain_type: A class.
        :return: The descriptor of exactly this descriptor class managing a field of the class, declared on the class
            or else on the nearest class it inherits the field from, its role takers' classes included; None if no
            such class declares one.
        """
        for declaring_type in cls._types_a_domain_inherits_fields_from(
            domain_type=domain_type
        ):
            for attribute in vars(declaring_type).values():
                if type(attribute) is cls:
                    return attribute
        return None

    @classmethod
    def super_properties(cls) -> list[type[PropertyDescriptor]]:
        """
        :return: The descriptor classes this descriptor class directly inherits from, its superproperties.
        """
        return [
            base
            for base in cls.__bases__
            if base is not PropertyDescriptor and issubclass(base, PropertyDescriptor)
        ]

    @classmethod
    def attribute_name(cls) -> str:
        """
        :return: The name of the attribute a field managed by a descriptor of this class has by convention.

        .. note:: The convention can differ from the field name an ontology declares for a name whose words are
            not told apart by case, such as ``HAS_PART``.
        """
        return to_snake_case(cls.__name__)

    def __post_init__(self):
        self._validate_non_redundant_domain()
        self._update_wrapped_field()
        self._update_domain_and_range()

    @classmethod
    def from_eql_attribute(cls, *, attribute: Attribute) -> Self:
        """
        :param attribute: The field as an attribute of a symbolic variable of its class,
            e.g. ``a(Person).parent_of``.
        :return: A descriptor of this class managing that field of that class.
        """
        return cls(
            domain=attribute._owner_class_, field_name=attribute._attribute_name_
        )

    @classmethod
    def chain_positions(cls) -> list[PropertyChainPosition]:
        """
        :return: The positions this descriptor class takes in the property chains that imply descriptor classes.
        """
        return [
            PropertyChainPosition(
                implied_descriptor=implied_descriptor, chain=chain, index=index
            )
            for implied_descriptor in dict.fromkeys(
                recursive_subclasses(PropertyDescriptor)
            )
            if issubclass(implied_descriptor, HasChainAxioms)
            for chain in implied_descriptor.get_chain_axioms()
            for index in chain.positions_of(descriptor_class=cls)
        ]

    @cached_property
    def private_attr_name(self) -> str:
        """
        The name of the private attribute that stores the values on the owner instance.
        """
        return f"_{self.wrapped_field.name}"

    def _validate_non_redundant_domain(self):
        """
        Validate that this exact descriptor type has not already been defined for this domain type.
        """
        if self.domain in self.domain_range_map[self.__class__]:
            raise ValueError(
                f"Domain {self.domain} already exists, cannot define same descriptor more than once in "
                f"the same class"
            )

    def _update_wrapped_field(self):
        """
        Set the wrapped field attribute using the domain type and field name.
        """
        field_ = [f for f in fields(self.domain) if f.name == self.field_name][0]
        self.wrapped_field = WrappedField(
            clazz=WrappedClass(clazz=self.domain),
            field=field_,
            property_descriptor=self,
        )

    @cached_property
    def is_iterable(self):
        """Whether the field is iterable or not"""
        return self.wrapped_field.is_iterable

    def _update_domain_and_range(self):
        """
        Update the domain and range sets and the domain-range map for this descriptor type.
        """
        self._register_for_domain(domain=self.domain)

    def _register_for_domain(self, *, domain: SymbolType) -> None:
        """
        Register the domain as a domain of this descriptor type and its super descriptor types.
        """
        range_type = self.wrapped_field.type_endpoint
        if not issubclass(range_type, Symbol):
            raise RangeIsNotASymbol(
                descriptor_type=self.__class__, range_type=range_type
            )
        self.domain_range_map[self.__class__][domain] = range_type
        for super_class in self.__class__.__mro__:
            if (super_class is PropertyDescriptor) or not issubclass(
                super_class, PropertyDescriptor
            ):
                continue
            self.all_domains[super_class].add(domain)
            self.all_ranges[super_class].add(range_type)

    @classmethod
    def get_descriptor_instance_for_domain_type(
        cls, *, domain_type: SymbolType
    ) -> PropertyDescriptor:
        """
        :param domain_type: A class whose instances have the field this descriptor type manages.
        :return: The descriptor instance declared for the class, or else for the nearest class it inherits the field
            from, its role takers' classes included.
        :raises DescriptorNotDeclaredForDomain: If neither the class nor a class it inherits from declares it.
        """
        descriptor = cls.declared_by(domain_type=domain_type)
        if descriptor is None:
            raise DescriptorNotDeclaredForDomain(
                descriptor_type=cls, domain_type=domain_type
            )
        return descriptor

    @staticmethod
    def _types_a_domain_inherits_fields_from(*, domain_type: type) -> Iterator[type]:
        """
        :return: The classes of the method resolution order of the domain type, followed by those of the role-taker
            type when the domain type is a role.
        """
        yield from domain_type.__mro__
        if issubclass(domain_type, Role) and domain_type is not Role:
            yield from PropertyDescriptor._types_a_domain_inherits_fields_from(
                domain_type=domain_type.get_role_taker_type()
            )

    @classmethod
    def update_domains_that_are_axiomatized_on_properties(
        cls, *, module: ModuleType
    ) -> None:
        """
        Register every class of the module whose classification axiom mentions a property as a domain of the
        property's descriptor type.
        """
        for domain_type in classes_of_module(module):
            if not issubclass(domain_type, ClassifiedByAxiom):
                continue
            for descriptor_type in HasProperty.descriptor_types_in_axiom_of(
                cls=domain_type
            ):
                descriptor_type.get_descriptor_instance_for_domain_type(
                    domain_type=domain_type
                )._register_for_domain(domain=domain_type)

    @cached_property
    def range(self) -> SymbolType:
        """
        The range type for this descriptor instance.
        """
        return self.domain_range_map[self.__class__][self.domain]

    def add_relation_to_the_graph_and_apply_implications(
        self, *, domain_value: Symbol, range_value: Symbol, inferred: bool = False
    ) -> None:
        """
        Add the relation between the domain_value and the range_value to the symbol graph and apply all implications of
        the relation.

        :param domain_value: The domain value (i.e., the instance that this descriptor is attached to).
        :param range_value: The range value (i.e., the value to set on the managed attribute, and is the target of the
         relation).
        :param inferred: Whether the relation is inferred or not.
        """
        if domain_value and range_value:
            for v in make_set(range_value):
                PropertyDescriptorRelation(
                    source=domain_value,
                    target=v,
                    wrapped_field=self.wrapped_field,
                    inferred=inferred,
                ).add_to_graph_and_apply_implications()

    def read(self, *, instance: Symbol) -> Any:
        value = getattr(instance, self.private_attr_name)
        self._bind_owner_if_container_type(value=value, owner=instance)
        return value

    @staticmethod
    def _bind_owner_if_container_type(
        *, value: Iterable[Symbol] | Symbol, owner: Any | None = None
    ):
        """
        Bind the owner instance to the monitored container if the value is a MonitoredContainer type.

        :param value: The value to check and bind the owner to if it is a MonitoredContainer type.
        :param owner: The owner instance.
        """
        if (
            isinstance(value, MonitoredContainer)
            and getattr(value, "owner", None) is not owner
        ):
            value._bind_owner(owner=owner)

    def _ensure_monitored_type(
        self, *, value: Iterable[Symbol] | Symbol, obj: Any | None = None
    ) -> MonitoredContainer[Symbol] | Symbol:
        """
        Ensure that the value is a monitored container type or is not iterable.

        :param value: The value to ensure its type.
        :param obj: The owner instance.
        :return: The value with a monitored container-type if it is iterable, otherwise the value itself.
        """
        if self.is_iterable and not isinstance(value, MonitoredContainer):
            try:
                monitored_type = monitored_type_map[type(value)]
            except KeyError:
                raise UnMonitoredContainerTypeForDescriptor(
                    clazz=self.domain,
                    field_name=self.wrapped_field.name,
                    container_type=type(value),
                )
            monitored_value = monitored_type(descriptor=self)
            for v in make_set(value):
                monitored_value._add_item(item=v, inferred=False)
            value = monitored_value
        return value

    def write(self, *, instance: Symbol, value: Any) -> None:
        attr = getattr(instance, self.private_attr_name, None)
        if self.is_iterable and not isinstance(attr, MonitoredContainer):
            attr = self._ensure_monitored_type(value=value, obj=instance)
            self._bind_owner_if_container_type(value=attr, owner=instance)
            setattr(instance, self.private_attr_name, attr)
        if isinstance(attr, MonitoredContainer):
            attr._clear()
            for v in make_set(value):
                attr._add_item(item=v, inferred=False)
        else:
            setattr(instance, self.private_attr_name, value)
            self.add_relation_to_the_graph_and_apply_implications(
                domain_value=instance, range_value=value
            )

    def update_value(
        self,
        *,
        domain_value: Symbol,
        range_value: Symbol,
    ) -> bool:
        """Update the value of the managed attribute

        :param domain_value: The domain value to update (i.e., the instance that this descriptor is attached to).
        :param range_value: The range value to update (i.e., the value to set on the managed attribute).
        """
        v = getattr(domain_value, self.private_attr_name)
        updated = False
        if isinstance(v, MonitoredContainer):
            updated = v._update(value=range_value, add_relation_to_the_graph=False)
        elif v != range_value:
            setattr(domain_value, self.private_attr_name, range_value)
            updated = True
        return updated

    @classmethod
    @memoize
    def get_association_of_source_type(
        cls,
        *,
        domain_type: type[Symbol] | WrappedClass,
    ) -> Association | AssociationThroughRoleTaker | None:
        """
        Get the association that has as a source the given domain type and as a field type this descriptor class.

        :param domain_type: The domain type that has an associated field with this descriptor class.
        """
        class_diagram = SymbolGraph().class_diagram
        association_condition = lambda association: (
            type(association.wrapped_field.property_descriptor) is cls
        )
        result = next(
            class_diagram.get_outgoing_associations_with_condition(
                clazz=domain_type, condition=association_condition
            ),
            None,
        )
        return result

    @classmethod
    @memoize
    def get_superproperties_associations(
        cls,
        *,
        domain_type: SymbolType | WrappedClass,
    ) -> tuple[Association, ...]:
        """
        :param domain_type: The domain type that has the required association(s).
        :return: The associations that have the given domain type as a source and have a descriptor type that
         is a super class of this descriptor class.
        """

        def association_condition(association: Association) -> bool:
            return (
                issubclass(cls, type(association.wrapped_field.property_descriptor))
                and type(association.wrapped_field.property_descriptor) is not cls
            )

        class_diagram = SymbolGraph().class_diagram

        associations_generator = class_diagram.get_outgoing_associations_with_condition(
            clazz=domain_type, condition=association_condition
        )
        return tuple(associations_generator)


@dataclass(eq=False, kw_only=True)
class HasProperty(Predicate):
    """
    Predicate asserting that an instance has an attribute for the property of a
    descriptor class.
    """

    instance: Any
    """
    The instance that is checked.
    """

    property_descriptor_type: type[PropertyDescriptor]
    """
    The descriptor class of the property.
    """

    def __call__(self) -> bool:
        return hasattr(self.instance, self.property_descriptor_type.attribute_name())

    @staticmethod
    @lru_cache(maxsize=None)
    def descriptor_types_in_axiom_of(
        *,
        cls: type,
    ) -> tuple[type[PropertyDescriptor], ...]:
        """
        :param cls: A class with a classification axiom.
        :return: The descriptor types of the properties the axiom requires an individual to have.
        """
        conditions = cls.axiom(candidate=variable(AnonymousClass, None))
        return tuple(
            dict.fromkeys(
                expression._kwargs_["property_descriptor_type"]
                for condition in conditions
                for expression in (condition, *condition._descendants_)
                if isinstance(expression, InstantiatedVariable)
                and issubclass(expression._type_, HasProperty)
            )
        )

    @classmethod
    def _verbalization_fragment_(
        cls, *, fields: RenderedFields
    ) -> VerbalizationFragment:
        """:return: the clause *"<instance> has <property_descriptor_type>"*."""
        return clause(
            Noun(content=fields["instance"]),
            Verb(lemma="have"),
            Noun(content=fields["property_descriptor_type"]),
        )

    @classmethod
    def _example_operand_values_(cls) -> dict[str, Any]:
        """
        A descriptor class stands for :attr:`property_descriptor_type`, see
        :meth:`~krrood.entity_query_language.predicate.SymbolicCallable._example_operand_values_`.
        """
        return {"property_descriptor_type": PropertyDescriptor}
