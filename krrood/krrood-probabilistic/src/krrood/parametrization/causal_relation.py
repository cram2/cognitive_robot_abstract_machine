"""
Causal relations between the variables of a class, kept in the class diagram next to the
relations between classes.
"""

from __future__ import annotations

import inspect
from abc import ABC, abstractmethod
from enum import StrEnum
from dataclasses import dataclass

from krrood.probabilistic_models.causal_structure.exceptions import UnknownGraphNode
from krrood.probabilistic_models.causal_structure.graph import (
    CausalGraph,
    EdgeMark,
    EdgeMarkedGraph,
    GraphEdge,
    GraphNode,
)
from typing_extensions import Any, Iterable

from krrood.class_diagrams.class_diagram import (
    ClassDiagram,
    ClassRelation,
    WrappedClass,
)
from krrood.class_diagrams.wrapped_field import WrappedField
from krrood.entity_query_language.core.mapped_variable import (
    Attribute,
    Call,
    MappedVariable,
)
from krrood.parametrization.feature_extraction.collection_association import (
    CollectionAssociation,
)

# %% what a causal relation connects


@dataclass(kw_only=True, frozen=True)
class CausalEndpoint(ABC):
    """
    One end of a causal relation: a variable of the class the relation belongs to.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """
        :return: The name of the variable, as a query's parameters name it.
        """


@dataclass(kw_only=True, frozen=True)
class FieldChainEndpoint(CausalEndpoint, ABC):
    """
    A variable read from an instance of the class along a chain of fields.
    """

    fields: tuple[WrappedField, ...]
    """
    The fields from the class on, the first one declared by the class itself.
    """

    @staticmethod
    def read_chain(*, instance: Any, fields: tuple[WrappedField, ...]) -> Any:
        """
        :param instance: An object.
        :param fields: A chain of fields, the first one declared by the class of
            ``instance`` and each next one by the class of the value before it.
        :return: The value at the end of the chain: for the fields ``carton`` and
            ``density``, ``instance.carton.density``.
        """
        reached = instance
        for wrapped_field in fields:
            # a field known only by its name can only be read with getattr
            reached = getattr(reached, wrapped_field.name)
        return reached

    @staticmethod
    def from_access_path(
        *, class_diagram: ClassDiagram, access_path: Iterable[MappedVariable]
    ) -> FieldChainEndpoint:
        """
        :param class_diagram: The diagram holding every class whose field the path
            reads.
        :param access_path: The steps of a symbolic attribute, from the class on.
        :return: The value a property computes if the last step reads one, else the
            attribute the steps reach.
        """
        steps = [step for step in access_path if isinstance(step, Attribute)]
        last = steps[-1]
        # a member known only by its name can only be looked up by it
        member = inspect.getattr_static(last._owner_class_, last._attribute_name_, None)
        if not isinstance(member, property):
            return AttributeEndpoint.along(
                class_diagram=class_diagram, access_path=steps
            )
        return PropertyEndpoint(
            fields=AttributeEndpoint.along(
                class_diagram=class_diagram, access_path=steps[:-1]
            ).fields,
            computed=member,
        )

    @abstractmethod
    def read_value(self, *, instance: Any) -> Any:
        """
        :param instance: An instance of the class.
        :return: The value of this variable for it.
        """

    @property
    @abstractmethod
    def variable_name(self) -> str:
        """
        :return: The name of the variable on the object that bears it.
        """

    @abstractmethod
    def read_bearer(self, *, instance: Any) -> Any:
        """
        :param instance: An instance of the class.
        :return: The object whose variable this is, reached from ``instance``.
        """


@dataclass(kw_only=True, frozen=True)
class AttributeEndpoint(FieldChainEndpoint):
    """
    An attribute reached from the class through a chain of fields, the last one the
    attribute itself.

    Through a field that holds a collection, it is that attribute of every part in the
    collection.
    """

    def read_value(self, *, instance: Any) -> Any:
        return self.read_chain(instance=instance, fields=self.fields)

    @property
    def variable_name(self) -> str:
        return self.fields[-1].name

    def read_bearer(self, *, instance: Any) -> Any:
        return self.read_chain(instance=instance, fields=self.fields[:-1])

    @classmethod
    def along(
        cls, *, class_diagram: ClassDiagram, access_path: Iterable[MappedVariable]
    ) -> AttributeEndpoint:
        """
        :param class_diagram: The diagram holding every class on the path.
        :param access_path: The steps of a symbolic attribute, from the class on.
        :return: The attribute the steps reach.
        :raises ClassIsUnMappedInClassDiagram: If a class on the path is not in the
            diagram.
        :raises FieldIsUnMappedInClassDiagram: If a step names a field its class does
            not have.
        """
        return cls(
            fields=tuple(
                class_diagram.get_wrapped_class(clazz=step._owner_class_).get_field(
                    name=step._attribute_name_
                )
                for step in access_path
                if isinstance(step, Attribute)
            )
        )

    @property
    def name(self) -> str:
        return ".".join(
            [self.fields[0].clazz.name]
            + [wrapped_field.name for wrapped_field in self.fields]
        )


@dataclass(kw_only=True, frozen=True)
class AggregationStatisticEndpoint(CausalEndpoint, ABC):
    """
    An aggregation statistic over the parts in one of the collections of the class, or
    of every part in one of its collections.
    """

    collection: WrappedField | None = None
    """
    The field of the class holding the parts the statistic is computed for, or ``None``
    if it is computed for the class itself.
    """

    @property
    @abstractmethod
    def statistic_name(self) -> str:
        """
        :return: The name of the statistic, as the circuit of the parts names it.
        """

    @property
    def name(self) -> str:
        if self.collection is None:
            return self.statistic_name
        return ".".join(
            [self.collection.clazz.name, self.collection.name, self.statistic_name]
        )


@dataclass(kw_only=True, frozen=True)
class StatisticEndpoint(AggregationStatisticEndpoint):
    """
    An aggregation statistic the class declares.
    """

    statistic: Call
    """
    The symbolic call of the statistic method.
    """

    @property
    def statistic_name(self) -> str:
        return self.statistic._name_


@dataclass(kw_only=True, frozen=True)
class PartClassCountEndpoint(AggregationStatisticEndpoint):
    """
    The number of parts of one concrete class in one collection relation, which the
    circuit models without the class declaring it.
    """

    relation: CollectionAssociation
    """
    The relation holding the parts.
    """

    part_class: type
    """
    The concrete class of the parts counted.
    """

    @property
    def statistic_name(self) -> str:
        return self.relation.count_name(part_class=self.part_class)


@dataclass(kw_only=True, frozen=True)
class SuccessionCountEndpoint(AggregationStatisticEndpoint):
    """
    How often a part of one concrete class directly follows a part of another in an
    ordered collection relation, which the circuit models without the class declaring
    it.
    """

    relation: CollectionAssociation
    """
    The relation holding the parts.
    """

    predecessor_class: type
    """
    The concrete class of the earlier part.
    """

    successor_class: type
    """
    The concrete class of the part directly after it.
    """

    @property
    def statistic_name(self) -> str:
        return self.relation.transition_count_name(
            predecessor_class=self.predecessor_class,
            successor_class=self.successor_class,
        )


@dataclass(kw_only=True, frozen=True)
class PropertyEndpoint(FieldChainEndpoint):
    """
    A value a property computes rather than stores: of the class itself, or of the
    object a chain of fields reaches from it.
    """

    fields: tuple[WrappedField, ...] = ()
    """
    The fields from the class to the object whose property computes the value, the first
    one declared by the class itself; empty for a property of the class.
    """

    computed: property
    """
    The property computing the value.
    """

    @property
    def name(self) -> str:
        owner = (
            self.fields[0].clazz.name
            if self.fields
            else self.computed.fget.__qualname__.split(".")[0]
        )
        return ".".join(
            [owner]
            + [wrapped_field.name for wrapped_field in self.fields]
            + [self.computed.fget.__name__]
        )

    def read_value(self, *, instance: Any) -> Any:
        """
        :return: What the property named as :attr:`computed` computes for the object
            :attr:`fields` reach from ``instance``, as that object's class computes it.
        """
        # a property known only by its name can only be read with getattr
        return getattr(self.read_bearer(instance=instance), self.variable_name)

    @property
    def variable_name(self) -> str:
        return self.computed.fget.__name__

    def read_bearer(self, *, instance: Any) -> Any:
        return self.read_chain(instance=instance, fields=self.fields)


@dataclass(kw_only=True, frozen=True)
class OutcomeEndpoint(CausalEndpoint):
    """
    An outcome of running the class, such as whether an action kept the object it
    grasped.
    """

    outcome: StrEnum
    """
    The outcome, a member of the enumeration of the class's outcomes.
    """

    @property
    def name(self) -> str:
        return self.outcome.value


# %% the relation


@dataclass(kw_only=True, eq=False)
class CausalRelation(ClassRelation):
    """
    A causal relation between two variables of one class: a loop on that class in the
    class diagram, which shows at each end whether that end is caused.
    """

    first: CausalEndpoint
    """
    The variable at one end.
    """

    second: CausalEndpoint
    """
    The variable at the other end.
    """

    mark_at_first: EdgeMark
    """
    What the relation shows at :attr:`first`.
    """

    mark_at_second: EdgeMark
    """
    What the relation shows at :attr:`second`.
    """

    scope: str | None = None
    """
    The name of the collection whose table the relation was learned from, for a
    structure learned one graph per collection; ``None`` for the class table.
    """

    @classmethod
    def directed(
        cls, *, owner: WrappedClass, cause: CausalEndpoint, effect: CausalEndpoint
    ) -> CausalRelation:
        """
        :param owner: The class whose variables the relation connects.
        :param cause: The variable that acts on ``effect``.
        :param effect: The variable it acts on.
        :return: The relation that ``cause`` causes ``effect``.
        """
        return cls(
            source=owner,
            target=owner,
            first=cause,
            second=effect,
            mark_at_first=EdgeMark.TAIL,
            mark_at_second=EdgeMark.ARROW,
        )

    @classmethod
    def between(
        cls,
        *,
        class_diagram: ClassDiagram,
        cause: Attribute,
        effect: Attribute | StrEnum,
    ) -> CausalRelation:
        """
        :param class_diagram: The diagram holding every class whose field the
            attributes read.
        :param cause: A symbolic attribute of a variable of the class, as an entity
            query reads it.
        :param effect: Another symbolic attribute of that variable, or an outcome of
            running the class.
        :return: The relation that ``cause`` causes ``effect``.
        """
        owner = class_diagram.get_wrapped_class(
            clazz=cause._access_path_[0]._owner_class_
        )
        return cls.directed(
            owner=owner,
            cause=FieldChainEndpoint.from_access_path(
                class_diagram=class_diagram, access_path=cause._access_path_
            ),
            effect=(
                OutcomeEndpoint(outcome=effect)
                if isinstance(effect, StrEnum)
                else FieldChainEndpoint.from_access_path(
                    class_diagram=class_diagram, access_path=effect._access_path_
                )
            ),
        )

    def edge_among(self, *, node_of: dict[str, GraphNode]) -> GraphEdge:
        """
        :param node_of: The node of every variable, by the variable's name.
        :return: The relation as an edge between the nodes of its two variables.
        :raises UnknownGraphNode: If no node stands for one of them.
        """
        for endpoint in (self.first, self.second):
            if endpoint.name not in node_of:
                raise UnknownGraphNode(name=endpoint.name, known_names=list(node_of))
        return GraphEdge(
            first=node_of[self.first.name],
            second=node_of[self.second.name],
            mark_at_first=self.mark_at_first,
            mark_at_second=self.mark_at_second,
        )

    def __str__(self):
        """
        :return: The relation as ``causal(first, second)``, by its variables' names.
        """
        return f"causal({self.first.name}, {self.second.name})"


# %% the causal relations of one class


@dataclass(kw_only=True)
class CausalRelationsOfClass:
    """
    The causal relations a class diagram holds for one class.
    """

    class_diagram: ClassDiagram
    """
    The diagram holding the relations.
    """

    owner: WrappedClass
    """
    The class whose variables the relations connect.
    """

    @property
    def relations(self) -> tuple[CausalRelation, ...]:
        """
        :return: The causal relations of the class.
        """
        return tuple(
            relation
            for relation in self.class_diagram.get_out_edges(cls=self.owner)
            if isinstance(relation, CausalRelation)
        )

    def replace_relations(self, *, relations: Iterable[CausalRelation]) -> None:
        """
        Replace every causal relation of the class.

        :param relations: The new relations, each a loop on :attr:`owner`.
        """
        for relation in self.relations:
            self.class_diagram.remove_relation(relation=relation)
        for relation in relations:
            self.class_diagram.add_relation(relation=relation)

    def causal_graph(
        self,
        *,
        nodes: list[GraphNode],
        graph_class: type[EdgeMarkedGraph] = CausalGraph,
        scope: str | None = None,
    ) -> EdgeMarkedGraph:
        """
        :param nodes: A node for each variable the relations connect, and any others.
        :param graph_class: The kind of graph the relations are read as.
        :param scope: The scope whose relations to read, as :attr:`CausalRelation.scope`
            names it.
        :return: The graph over the nodes, with one edge per relation of the scope.
        :raises UnknownGraphNode: If a relation connects a variable no node stands for.
        """
        node_of = {node.name: node for node in nodes}
        return graph_class.from_edges(
            nodes=nodes,
            edges=[
                relation.edge_among(node_of=node_of)
                for relation in self.relations
                if relation.scope == scope
            ],
        )
