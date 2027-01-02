"""
Grounding relational probabilistic circuits for queries, independent of the circuit type.
"""

from __future__ import annotations

import copy
import enum
import itertools
import logging
from dataclasses import dataclass, field, replace

import numpy as np
from krrood.entity_query_language.query.unstated_field_generation import (
    UnstatedFieldGeneration,
)
from krrood.parametrization.random_variable_generation import RelationGeneration
from krrood.random_events.product_algebra import Event
from sortedcontainers import SortedSet
from typing_extensions import TYPE_CHECKING, Any, Generic, Sequence, TypeVar

from krrood.patterns.subclass_safe_generic import SubClassSafeGeneric
from krrood.probabilistic_models.probabilistic_model import PartialPointType
from krrood.probabilistic_models.probabilistic_circuit.groundable_circuit import (
    ConditionedCopies,
    GroundableCircuit,
    NodeType,
    ProductsOfCopies,
)
from krrood.probabilistic_models.probabilistic_circuit.relational.exceptions import (
    CircuitNotFittedError,
    InvalidMonteCarloSampleCountError,
    OpenRelationNotGroundableError,
    UndeterminedLatentsNotModelledError,
    UndeterminedLatentsNotPartitionedError,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.array_types import (
    DenseEdgeValues,
)
from krrood.random_events.interval import Interval
from krrood.random_events.variable import Variable

if TYPE_CHECKING:
    from krrood.entity_query_language.query.match import Match
    from krrood.probabilistic_models.probabilistic_circuit.relational.relational_probabilistic_circuit import (
        CollectionDistributionTemplate,
        RelationalProbabilisticCircuit,
    )

logger = logging.getLogger(__name__)

CircuitType = TypeVar("CircuitType", bound=GroundableCircuit)
"""
The circuit type a relational circuit is fitted and grounded in.
"""


class GroundingMode(enum.IntEnum):
    """
    How a grounded circuit represents the aggregation statistics a query leaves
    undetermined.
    """

    SAMPLED = enum.auto()
    """
    One instance per distinct sample of the statistics.
    """

    EXACT = enum.auto()
    """
    One instance per branch of the fitted partition over the statistics.
    """


@dataclass(kw_only=True)
class GroundedPartTemplate(Generic[CircuitType], SubClassSafeGeneric):
    """
    The grounded template of one child object.
    """

    circuit: CircuitType
    """
    The grounded template, shared by every child object whose query has the same shape.
    """

    grounded_prefix: str
    """
    The namespace of the child object the template was grounded for.
    """

    prefix: str
    """
    The namespace of the child object.
    """

    template_distribution: RelationalProbabilisticCircuit
    """
    The fitted template of the class of the child object.
    """


@dataclass(kw_only=True)
class WeightedAssignments:
    """
    Assignments of the undetermined latents with their log-weights at one mounting
    node.
    """

    assignments: list[PartialPointType]
    """
    The assignments.
    """

    log_weights: list[float]
    """
    The log-weight of every assignment.
    """


@dataclass(kw_only=True)
class InstanceMixture:
    """
    The instances of a collection relation and their weights at every mounting node.
    """

    assignments: list[PartialPointType]
    """
    The distinct assignments of the undetermined latents, one instance each.
    """

    log_weights: DenseEdgeValues
    """
    The weight of every instance at every mounting node, shape (#mounting nodes,
    #instances), ``-inf`` where a node does not use an instance.
    """

    @classmethod
    def from_node_local_assignments(
        cls,
        *,
        node_local_assignments: list[WeightedAssignments],
        latents: SortedSet[Variable],
    ) -> InstanceMixture:
        """
        :param node_local_assignments: The assignments every mounting node mixes.
        :param latents: The variables the assignments assign.
        :return: The mixture over the distinct assignments of all nodes.
        """
        index_of_key: dict[tuple[Any, ...], int] = {}
        assignments: list[PartialPointType] = []
        for node_assignments in node_local_assignments:
            for assignment in node_assignments.assignments:
                key = cls.assignment_key(assignment=assignment, latents=latents)
                if key not in index_of_key:
                    index_of_key[key] = len(assignments)
                    assignments.append(assignment)
        log_weights = np.full((len(node_local_assignments), len(assignments)), -np.inf)
        for node, node_assignments in enumerate(node_local_assignments):
            for assignment, log_weight in zip(
                node_assignments.assignments, node_assignments.log_weights
            ):
                key = cls.assignment_key(assignment=assignment, latents=latents)
                log_weights[node, index_of_key[key]] = log_weight
        return cls(assignments=assignments, log_weights=log_weights)

    @staticmethod
    def assignment_key(
        *, assignment: PartialPointType, latents: SortedSet[Variable]
    ) -> tuple[Any, ...]:
        """
        :param assignment: An assignment of the latents.
        :param latents: The variables the assignment assigns.
        :return: The values of the assignment, in the order of the latents.
        """
        return tuple(assignment[variable] for variable in latents)


@dataclass(kw_only=True)
class PartitionMixture(InstanceMixture, Generic[CircuitType], SubClassSafeGeneric):
    """
    A mixture with one instance per branch of the exact partition over the undetermined
    latents.
    """

    branches: list[CircuitType] = field(default_factory=list)
    """
    The branch of every instance, as a circuit over the undetermined latents.
    """


@dataclass(kw_only=True)
class ExchangeablePartGrounder(Generic[NodeType], SubClassSafeGeneric):
    """
    Grounds one exchangeable part into the class circuit, in place, through the
    operations on nodes that every groundable circuit provides.
    """

    circuit: GroundableCircuit[NodeType]
    """
    The working class circuit.
    """

    template: CollectionDistributionTemplate
    """
    The fitted template whose collection relation is being grounded.
    """

    part_templates: list[GroundedPartTemplate]
    """
    The grounded template of every child object of the relation.
    """

    determined_statistics: PartialPointType
    """
    Aggregation statistics determinable from the query.
    """

    undetermined_latents: SortedSet[Variable] = field(default_factory=SortedSet)
    """
    Latent variables the query leaves undetermined.
    """

    monte_carlo_sample_count: int = 10
    """
    Number of samples drawn of ``undetermined_latents``.
    """

    product_nodes_to_extend: list[NodeType] = field(init=False, default_factory=list)
    """
    The nodes of the class circuit that the instances are mounted at.
    """

    def ground(self, *, grounding_mode: GroundingMode) -> None:
        """
        Mount the instances of the part into the class circuit.

        :param grounding_mode: How to represent the undetermined statistics.
        :raises UndeterminedLatentsNotPartitionedError: If the grounding mode is
            ``EXACT`` and the fitted partition of the undetermined statistics is not
            disjoint.
        """
        self.circuit.condition_on_point_in_place(point=self.determined_statistics)
        self.product_nodes_to_extend = self.circuit.lowest_product_nodes_over(
            variables=SortedSet(self.template.latent_variables)
        )
        if not self.undetermined_latents:
            self.single_instance()
            return
        if grounding_mode is GroundingMode.EXACT:
            self.partition_mixture(mixture=self.exact_partition_mixture())
        else:
            self.sampled_mixture(mixture=self.monte_carlo_mixture())

    def remove_undetermined_latents(self) -> None:
        """
        Remove the undetermined latents from the class circuit in place, keeping the
        mounting nodes.
        """
        self.product_nodes_to_extend = self.circuit.remove_variables_in_place(
            variables=self.undetermined_latents, nodes=self.product_nodes_to_extend
        )

    # %% mounting the instances

    def single_instance(self) -> None:
        """
        Mount the part as one instance at every mounting node; an instance of nothing
        but parts without variables of their own is a factor of one, and is left out.
        """
        instances = self.instances(statistics=[self.determined_statistics])
        if not instances.conditioned_copies:
            return
        self.circuit.multiply_nodes_by_mixtures(
            nodes=self.product_nodes_to_extend,
            products=instances,
            log_weights=None,
        )

    def sampled_mixture(self, *, mixture: InstanceMixture) -> None:
        """
        Mount the part as a mixture of one instance per sampled assignment, each
        carrying its assignment as point masses.

        :param mixture: The sampled assignments with their weights at every mounting
            node.
        """
        instances = self.instances(statistics=self.instance_statistics(mixture=mixture))
        instances.point_masses = {
            variable: [assignment[variable] for assignment in mixture.assignments]
            for variable in self.undetermined_latents
        }
        self.circuit.multiply_nodes_by_mixtures(
            nodes=self.product_nodes_to_extend,
            products=instances,
            log_weights=mixture.log_weights,
        )

    def partition_mixture(self, *, mixture: PartitionMixture) -> None:
        """
        Mount the part as a mixture of one instance per branch of the exact partition,
        each carrying its branch.

        :param mixture: The branches with their weights at every mounting node.
        """
        instances = self.instances(statistics=self.instance_statistics(mixture=mixture))
        instances.components = mixture.branches
        self.circuit.multiply_nodes_by_mixtures(
            nodes=self.product_nodes_to_extend,
            products=instances,
            log_weights=mixture.log_weights,
        )

    def instance_statistics(
        self, *, mixture: InstanceMixture
    ) -> list[PartialPointType]:
        """
        :param mixture: The assignments of the undetermined statistics.
        :return: The values of every aggregation statistic, one assignment per instance.
        """
        return [
            {**self.determined_statistics, **assignment}
            for assignment in mixture.assignments
        ]

    def instances(self, *, statistics: list[PartialPointType]) -> ProductsOfCopies:
        """
        :param statistics: The values of every aggregation statistic, one assignment per
            instance.
        :return: The instances, each multiplying the template of every child object
            conditioned on its statistics; a template of nothing but the aggregation
            statistics, such as that of a part without fields, adds no factor.
        """
        conditioned_copies = []
        for part in self.part_templates:
            variables = SortedSet(
                variable
                for variable in part.circuit.variables
                if variable not in self.template.latent_variables
            )
            if not variables:
                continue
            conditioned_copies.append(
                ConditionedCopies(
                    circuit=part.circuit,
                    variables=variables,
                    renaming={
                        variable: self.template.variable_of_part(
                            variable=variable, part=part
                        )
                        for variable in variables
                    },
                )
            )
        return ProductsOfCopies(
            points=statistics, conditioned_copies=conditioned_copies
        )

    # %% weighing the instances

    def monte_carlo_mixture(self) -> InstanceMixture:
        """
        Sample the undetermined statistics and remove them from the class circuit.

        :return: The sampled assignments and their weights at every mounting node.
        """
        sampled_assignments = self._sample_undetermined_latents()
        node_local_assignments = [
            self._node_local_assignments(
                node=node, sampled_assignments=sampled_assignments
            )
            for node in self.product_nodes_to_extend
        ]
        self.remove_undetermined_latents()
        return InstanceMixture.from_node_local_assignments(
            node_local_assignments=node_local_assignments,
            latents=self.undetermined_latents,
        )

    def exact_partition_mixture(self) -> PartitionMixture[CircuitType]:
        """
        Weigh the branches of the fitted partition over the undetermined statistics and
        remove the statistics from the class circuit.

        :return: The branches, a representative assignment of each, and their weights
            at every mounting node.
        :raises UndeterminedLatentsNotModelledError: If the class circuit does not model
            the undetermined statistics.
        :raises UndeterminedLatentsNotPartitionedError: If the regions of the branches
            are not pairwise disjoint.
        """
        proposal = self.circuit.marginal(variables=self.undetermined_latents)
        if proposal is None:
            raise UndeterminedLatentsNotModelledError(
                undetermined_latents=list(self.undetermined_latents)
            )
        branch_regions = self._distinct_component_regions(proposal=proposal)
        if not self._undetermined_latents_partition_disjointly(
            branch_regions=branch_regions
        ):
            raise UndeterminedLatentsNotPartitionedError(
                undetermined_latents=list(self.undetermined_latents)
            )
        branches = [
            proposal.truncated(event=region).distribution for region in branch_regions
        ]

        # each node's weights must be read off the class circuit before the
        # undetermined latents are removed from it below
        log_weights = np.array(
            [
                self._branch_log_probabilities(
                    subcircuit=self.circuit.subcircuit_at(node=node),
                    undetermined_latents=self.undetermined_latents,
                    branch_regions=branch_regions,
                )
                for node in self.product_nodes_to_extend
            ]
        )
        self.remove_undetermined_latents()

        assignments = [
            self._representative_value(
                branch=branch, undetermined_latents=self.undetermined_latents
            )
            for branch in branches
        ]
        return PartitionMixture(
            assignments=assignments, log_weights=log_weights, branches=branches
        )

    def _sample_undetermined_latents(
        self, *, node: NodeType | None = None
    ) -> list[PartialPointType]:
        """
        :param node: A mounting node to sample below, instead of the whole class
            circuit.
        :return: The distinct sampled assignments of the undetermined latents.
        :raises InvalidMonteCarloSampleCountError: If the sample count is not positive.
        :raises UndeterminedLatentsNotModelledError: If the circuit does not model the
            undetermined latents.
        """
        if self.monte_carlo_sample_count < 1:
            raise InvalidMonteCarloSampleCountError(
                sample_count=self.monte_carlo_sample_count
            )
        source = self.circuit if node is None else self.circuit.subcircuit_at(node=node)
        proposal = source.marginal(variables=self.undetermined_latents)
        if proposal is None:
            raise UndeterminedLatentsNotModelledError(
                undetermined_latents=list(self.undetermined_latents)
            )
        samples = proposal.sample(number_of_samples=self.monte_carlo_sample_count)
        index_of_variable = proposal.variable_to_index_map
        unique_rows = {tuple(row) for row in samples.tolist()}
        return [
            {
                variable: row[index_of_variable[variable]]
                for variable in self.undetermined_latents
            }
            for row in (np.array(unique_row) for unique_row in unique_rows)
        ]

    def _node_local_latent_log_likelihoods(
        self, *, node: NodeType, latent_assignments: list[PartialPointType]
    ) -> list[float]:
        """
        :param node: A mounting node.
        :param latent_assignments: Assignments of the undetermined latents.
        :return: The log-likelihood of every assignment under the subcircuit of the
            node.
        """
        subcircuit = self.circuit.subcircuit_at(node=node)
        subcircuit.marginal_in_place(variables=self.undetermined_latents)
        index_of_variable = subcircuit.variable_to_index_map
        events = np.full((len(latent_assignments), len(index_of_variable)), np.nan)
        for row, assignment in enumerate(latent_assignments):
            for variable, value in assignment.items():
                events[row, index_of_variable[variable]] = value
        return [
            float(log_likelihood)
            for log_likelihood in subcircuit.log_likelihood(events=events)
        ]

    def _node_local_assignments(
        self, *, node: NodeType, sampled_assignments: list[PartialPointType]
    ) -> WeightedAssignments:
        """
        :param node: A mounting node.
        :param sampled_assignments: The assignments sampled from the whole circuit.
        :return: The assignments the node mixes, weighted by their likelihood below the
            node. These are its own samples if the node rules out all of
            ``sampled_assignments``.
        """
        log_weights = self._node_local_latent_log_likelihoods(
            node=node, latent_assignments=sampled_assignments
        )
        if any(log_weight > -np.inf for log_weight in log_weights):
            return WeightedAssignments(
                assignments=sampled_assignments, log_weights=log_weights
            )
        local_assignments = self._sample_undetermined_latents(node=node)
        return WeightedAssignments(
            assignments=local_assignments,
            log_weights=self._node_local_latent_log_likelihoods(
                node=node, latent_assignments=local_assignments
            ),
        )

    @staticmethod
    def _branch_log_probabilities(
        *,
        subcircuit: CircuitType,
        undetermined_latents: SortedSet[Variable],
        branch_regions: list[Event],
    ) -> list[float]:
        """
        :param subcircuit: The subcircuit below a mounting node.
        :param undetermined_latents: The variables the partition covers.
        :param branch_regions: The support of every branch.
        :return: The log-probability of every branch under the subcircuit.
        """
        subcircuit.marginal_in_place(variables=undetermined_latents)
        with np.errstate(divide="ignore"):
            return [
                float(np.log(subcircuit.probability(event=region)))
                for region in branch_regions
            ]

    @staticmethod
    def _distinct_component_regions(*, proposal: CircuitType) -> list[Event]:
        """
        :param proposal: The class circuit marginalized to the undetermined statistics.
        :return: The distinct supports of the components its root mixes, or its own
            support if the root does not mix. Components that the fitted circuit only
            separates by other variables have the same support here.
        """
        components = proposal.root_mixture_components() or [proposal]
        result = []
        for component in components:
            if component.support not in result:
                result.append(component.support)
        return result

    @staticmethod
    def _undetermined_latents_partition_disjointly(
        *,
        branch_regions: list[Event],
    ) -> bool:
        """
        :param branch_regions: The support of every branch.
        :return: Whether no two of the regions overlap and every instance can be tied to
            its region: there are at least two regions, or the only one is a point.
        """
        if len(branch_regions) == 1:
            return branch_regions[0].is_singleton()
        return all(
            left.intersection_with(other=right).is_empty()
            for left, right in itertools.combinations(branch_regions, 2)
        )

    @staticmethod
    def _representative_value(
        *, branch: CircuitType, undetermined_latents: SortedSet[Variable]
    ) -> PartialPointType:
        """
        :param branch: A branch of the exact partition.
        :param undetermined_latents: The variables the partition covers.
        :return: A point in the mode of the branch, to condition the instance of the
            branch on.
        """
        values = {}
        for variable in undetermined_latents:
            mode = (
                branch.marginal(variables=[variable])
                .log_mode(check_determinism=False)
                .event
            )
            region = mode.simple_sets[0][variable]

            values[variable] = (
                region.simple_sets[0].lower
                if isinstance(region, Interval)
                else next(iter(region))
            )
        return values


# %% grounding a relational circuit


@dataclass(kw_only=True)
class RelationalGrounding:
    """
    Grounds a relational probabilistic circuit for queries, in the circuit type it was
    fitted in.
    """

    relational_circuit: RelationalProbabilisticCircuit
    """
    The fitted relational circuit to ground.
    """

    grounding_mode: GroundingMode = GroundingMode.SAMPLED
    """
    How to represent the aggregation statistics a query leaves undetermined, for the
    relations of the circuit and of every nested template.
    """

    field_generation: UnstatedFieldGeneration = field(
        default_factory=RelationGeneration
    )
    """
    What generates the fields and relations a query does not state.
    """

    def ground(self, *, query: Match) -> GroundableCircuit:
        """
        :param query: An underspecified query whose structure determines which parts
            are grounded and how many child objects every collection relation contains;
            its unstated fields are left to :attr:`field_generation`.
        :return: The grounded circuit over all variables implied by the query, given the
            structure of each of its relations as far as the circuit models it, with a
            warning for every relation of which it does not.
        :raises CircuitNotFittedError: If the relational circuit is not fitted.
        :raises OpenRelationNotGroundableError: If the query leaves a relation open.
        """
        relational_circuit = self.relational_circuit
        if relational_circuit.class_probabilistic_circuit is None:
            raise CircuitNotFittedError()
        self.field_generation.state_fields_to_generate(expression=query)
        circuit = relational_circuit.class_probabilistic_circuit
        if not relational_circuit.collection_distribution_templates:
            return copy.deepcopy(circuit)
        for (
            relation_name,
            template,
        ) in relational_circuit.collection_distribution_templates.items():
            if template.relation.is_left_open_in(query=query):
                raise OpenRelationNotGroundableError(relation_name=relation_name)
        for template in relational_circuit.collection_distribution_templates.values():
            circuit = self.conditioned_on_stated_structure(
                circuit=circuit, template=template, query=query
            )
        for template in relational_circuit.collection_distribution_templates.values():
            self.part_grounder(
                circuit=circuit,
                template=template,
                query=query,
            ).ground(grounding_mode=self.grounding_mode)
        return circuit

    def conditioned_on_stated_structure(
        self,
        *,
        circuit: GroundableCircuit,
        template: CollectionDistributionTemplate,
        query: Match,
    ) -> GroundableCircuit:
        """
        Warn if the circuit gives the structure the query states for a relation no
        probability or has no position for a part.

        :param circuit: The class circuit, which is left unchanged.
        :param template: The fitted template of the relation.
        :param query: A query that states every part of the relation.
        :return: A copy of the circuit, conditioned on the structure if it is possible.
        """
        relation = template.relation
        part_classes = relation.part_classes_stated_in(query=query)
        conditioned = circuit.conditioned_on_point(
            point=self.stated_structure_of_relation(
                circuit=circuit, template=template, part_classes=part_classes
            )
        )
        part_class_names = ", ".join(part_class.__name__ for part_class in part_classes)
        if conditioned is None:
            logger.warning(
                "The circuit gives the parts [%s] of %s no probability, so the "
                "grounded circuit is not conditioned on them.",
                part_class_names,
                relation.qualified_field_name,
            )
            return copy.deepcopy(circuit)
        if not template.has_position_for_every_part(part_classes=part_classes):
            logger.warning(
                "The circuit has no position for every part of [%s] of %s, since no "
                "training instance held as many parts or a part of that class, so the "
                "grounded circuit is not conditioned on their positions.",
                part_class_names,
                relation.qualified_field_name,
            )
        return conditioned

    @staticmethod
    def stated_structure_of_relation(
        *,
        circuit: GroundableCircuit,
        template: CollectionDistributionTemplate,
        part_classes: Sequence[type],
    ) -> PartialPointType:
        """
        :param circuit: The copy of the fitted class circuit that is grounded.
        :param template: The fitted template of the relation.
        :param part_classes: The class of every part stated for the relation, in order.
        :return: How often each counted succession of part classes occurs among them,
            and, if there is a position for every part, the class of the part at every
            position, keyed by their variables.
        """
        variables_by_name = {variable.name: variable for variable in circuit.variables}
        succession_counts = {
            variables_by_name[name]: count
            for name, count in template.relation.succession_counts_of_part_classes(
                part_classes=part_classes
            ).items()
        }
        if not template.has_position_for_every_part(part_classes=part_classes):
            return succession_counts
        return {
            **succession_counts,
            **template.position_values(part_classes=part_classes),
        }

    def part_grounder(
        self,
        *,
        circuit: GroundableCircuit,
        template: CollectionDistributionTemplate,
        query: Match,
    ) -> ExchangeablePartGrounder:
        """
        :param circuit: The copy of the fitted class circuit that is grounded.
        :param template: The fitted template of the relation.
        :param query: The grounding query.
        :return: The grounder of the part, with the templates of its child objects
            grounded.
        """
        determined_statistics = {
            variable: value
            for variable, value in template.aggregation_statistic_values(
                query=query
            ).items()
            if self._is_concrete_statistic(variable=variable, value=value)
        }
        undetermined_latents = SortedSet(
            variable
            for variable in template.latent_variables
            if variable not in determined_statistics
        )
        return ExchangeablePartGrounder(
            circuit=circuit,
            template=template,
            part_templates=template.grounded_templates_of_parts(
                parts=template.relation.stated_parts_in(query=query),
                collection_name=(
                    f"{query._variable_}.{template.relation.wrapped_field.name}"
                ),
                ground=lambda part: self.ground_part(template=template, part=part),
            ),
            determined_statistics=determined_statistics,
            undetermined_latents=undetermined_latents,
            monte_carlo_sample_count=self.relational_circuit.monte_carlo_sample_count,
        )

    def ground_part(
        self, *, template: CollectionDistributionTemplate, part: Match
    ) -> GroundableCircuit:
        """
        :param template: The fitted template of the relation the part is in.
        :param part: A query part of the relation.
        :return: The template of the class of the part, grounded for it.
        """
        return replace(
            self,
            relational_circuit=template.template_of_part_class(part_class=part._type_),
        ).ground(query=part)

    @staticmethod
    def _is_concrete_statistic(*, variable: Variable, value: Any) -> bool:
        """
        :param variable: The latent variable the value belongs to.
        :param value: The observed aggregation value, either a concrete point or a range.
        :return: Whether the value designates exactly one element of the variable's
            domain.
        """
        return variable.make_value(value=value).is_singleton()
