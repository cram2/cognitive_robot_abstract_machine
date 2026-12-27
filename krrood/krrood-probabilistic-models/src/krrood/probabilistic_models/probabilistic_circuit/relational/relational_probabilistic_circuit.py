"""
Relational probabilistic circuits.

.. note::
    This module deliberately bridges ``krrood.probabilistic_models`` and ``krrood``: it
    imports krrood feature extraction here, while ``krrood.parametrization.model_registries``
    imports :class:`RelationalProbabilisticCircuit` back. This bidirectional coupling
    predates the relational refactor and is kept intentionally; it is the seam where
    krrood's symbolic feature extraction meets probabilistic_model's circuits.
"""

from __future__ import annotations

import copy
import functools
import itertools
import operator
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd
from typing_extensions import Any, Callable, Hashable, Sequence

from krrood.class_diagrams.utils import common_base_class
from krrood.ormatic.data_access_objects.schema import (
    DataAccessObjectSchema,
    get_dao_schema,
)
from krrood.ormatic.data_access_objects.helper import get_data_access_object_class
from krrood.parametrization.feature_extraction.feature_definition import (
    FeatureDefinition,
)
from krrood.parametrization.feature_extraction.feature_extractor import FeatureExtractor
from krrood.parametrization.feature_extraction.collection_association import (
    CollectionAssociation,
    EmptyPosition,
)
from krrood.ormatic.data_access_objects.helper import get_alternative_mapping
from krrood.patterns.field_metadata import JSONMetadata
from krrood.entity_query_language.core.mapped_variable import Index
from krrood.entity_query_language.query.match import Match
from krrood.probabilistic_models.learning.structure.jpt.jpt import JointProbabilityTree
from krrood.probabilistic_models.learning.learning_method import LearningMethod
from krrood.probabilistic_models.learning.structure.jpt.variables import (
    infer_variables_from_dataframe,
)
from krrood.probabilistic_models.probabilistic_model import (
    EventsOverVariables,
    ProbabilisticModel,
)
from krrood.probabilistic_models.probabilistic_circuit.groundable_circuit import (
    GroundableCircuit,
)
from krrood.probabilistic_models.probabilistic_circuit.relational.exceptions import (
    CircuitNotFittedError,
    InstanceNotOfClassError,
    MixedCircuitTypesError,
    NoCommonSuperclassError,
    SeveralPartClassesError,
    UnknownExchangeablePartsError,
    UnknownPartClassError,
)
from krrood.probabilistic_models.probabilistic_circuit.relational.relational_grounding import (
    CircuitType,
    GroundedPartTemplate,
    GroundingMode,
    RelationalGrounding,
)
from krrood.probabilistic_models.probabilistic_circuit.relational.part_learning_methods import (
    PartLearningMethods,
)
from krrood.probabilistic_models.probabilistic_circuit.relational.template import (
    RelationalDistributionTemplate,
)
from krrood.random_events.product_algebra import Event, SimpleEvent
from krrood.random_events.set import SetElement
from krrood.random_events.variable import Symbolic, Variable


@dataclass(kw_only=True)
class PartTrainingTable:
    """
    The rows the template of one exchangeable part is fitted on.
    """

    part_instances: list[Any]
    """
    The parts of every training instance, in row order.
    """

    rows: pd.DataFrame
    """
    One row per part: its instance's aggregation statistics, then its own attributes.
    """

    aggregation_names: list[str]
    """
    The names of the aggregation statistic columns.
    """

    example_positions: list[int]
    """
    Per row, the position among the training instances of the instance the part belongs
    to.
    """

    def one_part_per_example(self, *, seed: int) -> PartTrainingTable:
        """
        :param seed: The seed of the draw.
        :return: The table of one part per training instance that has any, drawn at
            random among its parts, in the order of the instances.
        """
        generator = np.random.default_rng(seed)
        positions = pd.Series(self.example_positions)
        drawn = [
            int(generator.choice(rows_of_example.index.to_numpy()))
            for _, rows_of_example in positions.groupby(positions, sort=True)
        ]
        return replace(
            self,
            part_instances=[self.part_instances[row] for row in drawn],
            rows=self.rows.iloc[drawn].reset_index(drop=True),
            example_positions=[self.example_positions[row] for row in drawn],
        )


@dataclass(kw_only=True)
class RelationalTrainingTables:
    """
    The tables a relational circuit is fitted on.
    """

    example_rows: pd.DataFrame
    """
    One row per training instance: its attributes and aggregation statistics.
    """

    part_tables: dict[str, PartTrainingTable]
    """
    The table of each exchangeable part.
    """

    def without_position_variables(
        self, *, circuit: RelationalProbabilisticCircuit
    ) -> RelationalTrainingTables:
        """
        :param circuit: The circuit fitted on the tables.
        :return: The tables without the columns of the class of the part at every
            position of the relations of the instances and of their parts.
        """
        return RelationalTrainingTables(
            example_rows=self.example_rows.drop(
                columns=[variable.name for variable in circuit.position_variables]
            ),
            part_tables={
                part: replace(
                    table,
                    rows=table.rows.drop(
                        columns=[
                            variable.name
                            for variable in circuit.collection_distribution_templates[
                                part
                            ].template_distribution.position_variables
                        ]
                    ),
                )
                for part, table in self.part_tables.items()
            },
        )


@dataclass(kw_only=True)
class CollectionDistributionTemplate(RelationalDistributionTemplate):
    """
    The fitted templates of one collection relation, ordered or not, one per concrete
    class of its parts, with the owner's aggregation statistics of the relation as
    latent variables; the owner's class circuit models the relation's structure at its
    :attr:`position_variables`.

    The class of a part chooses its template and never its position: given the classes
    of the parts in order, their attributes stay exchangeable.
    """

    relation: CollectionAssociation
    """
    The relation, with the concrete classes of its parts.
    """

    part_class_templates: list[RelationalProbabilisticCircuit]
    """
    The fitted template of every concrete class of the parts of the relation.
    """

    maximum_number_of_parts: int
    """
    The most parts any training instance held in the relation.
    """

    latent_variables: list[Variable] = field(default_factory=list)
    """
    Variables shared between the parent and child circuits that are used for
    conditioning but are not part of the final grounded distribution.
    """

    @property
    def position_variables(self) -> list[Symbolic]:
        """
        The variable of every position of the relation the class circuit models, one
        more than :attr:`maximum_number_of_parts`, so the last one is always empty.
        """
        return self.relation.position_variables(
            maximum_number_of_parts=self.maximum_number_of_parts
        )

    def has_position_for_every_part(self, *, part_classes: Sequence[type]) -> bool:
        """
        :param part_classes: The concrete class of every part of a relation.
        :return: Whether the :attr:`position_variables` can hold them: no more parts
            than in training, each of a class seen there.
        """
        return len(part_classes) <= self.maximum_number_of_parts and set(
            part_classes
        ) <= set(self.relation.part_classes)

    def position_values(
        self, *, part_classes: Sequence[type]
    ) -> dict[Symbolic, type | EmptyPosition]:
        """
        :param part_classes: The concrete class of every part of a relation, in order,
            for which :meth:`has_position_for_every_part` holds.
        :return: The value of each of the :attr:`position_variables`.
        """
        return self.relation.position_values(
            part_classes=part_classes, position_variables=self.position_variables
        )

    def sequence_event(
        self, *, classes_at_positions: Sequence[Sequence[type]]
    ) -> Event:
        """
        :param classes_at_positions: The classes admitted at every position up to the
            last part, in order.
        :return: The event that the relation holds as many parts, of these classes, and
            every later position is empty.
        """
        return SimpleEvent.from_data(
            {
                position: position.make_value(
                    value=(
                        classes_at_positions[index]
                        if index < len(classes_at_positions)
                        else [EmptyPosition.PAST_THE_LAST_PART]
                    )
                )
                for index, position in enumerate(self.position_variables)
            }
        ).as_composite_set()

    def sample_of_positions(self, *, part_classes: Sequence[type]) -> list[int]:
        """
        :param part_classes: The classes of the parts, as :meth:`position_values` takes
            them.
        :return: What a sample of the class circuit holds for the
            :attr:`position_variables`.
        """
        return [
            variable.domain.element_indices[value]
            for variable, value in self.position_values(
                part_classes=part_classes
            ).items()
        ]

    def possible_sequences(
        self,
        *,
        sequences: Sequence[Sequence[type]],
        class_circuit: ProbabilisticModel,
    ) -> list[Sequence[type]]:
        """
        :param sequences: The classes of the parts of structures of the relation, for
            each of which :meth:`has_position_for_every_part` holds.
        :param class_circuit: The circuit of the owner class.
        :return: Those the circuit gives a probability.
        """
        if not sequences:
            return []
        positions = self.position_variables
        [log_likelihoods] = class_circuit.log_likelihoods_under_marginals(
            event_groups=[
                EventsOverVariables(
                    variables=positions,
                    events=np.array(
                        [
                            self.sample_of_positions(part_classes=sequence)
                            for sequence in sequences
                        ]
                    ),
                )
            ]
        )
        return [
            sequence
            for sequence, log_likelihood in zip(sequences, log_likelihoods)
            if log_likelihood > -np.inf
        ]

    def event_of_sequences(self, *, sequences: Sequence[Sequence[type]]) -> Event:
        """
        :param sequences: The classes of the parts of different structures of the
            relation.
        :return: The event that the relation holds one of the structures.
        """
        if not sequences:
            return self.event_union(events=[])
        value_of_class = {
            element: SetElement.from_index(
                index=index, all_elements=self.position_variables[0].domain.all_elements
            ).as_composite_set()
            for element, index in self.position_variables[
                0
            ].domain.element_indices.items()
        }
        return Event.from_simple_sets(
            *(
                SimpleEvent.from_data(
                    {
                        position: value_of_class[value]
                        for position, value in self.position_values(
                            part_classes=sequence
                        ).items()
                    }
                )
                for sequence in sequences
            )
        )

    def event_union(self, *, events: Sequence[Event]) -> Event:
        """
        :param events: Events over the positions of the relation.
        :return: Their union, which holds nowhere if there are none.
        """
        impossible = (
            SimpleEvent.from_data(
                {position: position.domain for position in self.position_variables}
            )
            .as_composite_set()
            .complement()
        )
        return functools.reduce(operator.or_, events, impossible)

    @property
    def template_distribution(self) -> RelationalProbabilisticCircuit:
        """
        The template of the parts of a relation whose parts are of one concrete class.

        :raises SeveralPartClassesError: If the parts are of several concrete classes.
        """
        if len(self.part_class_templates) != 1:
            raise SeveralPartClassesError(
                relation_name=self.relation.wrapped_field.name,
                part_classes=[
                    template.class_ for template in self.part_class_templates
                ],
            )
        return self.part_class_templates[0]

    def template_of_part_class(
        self, *, part_class: type
    ) -> RelationalProbabilisticCircuit:
        """
        :param part_class: A concrete class of parts of the relation.
        :return: The template of the parts of that class.
        :raises UnknownPartClassError: If no part of that class was in the relation when
            it was fitted.
        """
        for template in self.part_class_templates:
            if template.class_ is part_class:
                return template
        raise UnknownPartClassError(
            relation_name=self.relation.wrapped_field.name,
            part_class=part_class,
            fitted_part_classes=[
                template.class_ for template in self.part_class_templates
            ],
        )

    def aggregation_statistic_values(self, *, query: Match) -> dict[Variable, Any]:
        """
        :param query: A query of the owner class that states every part of the relation.
        :return: The values of the aggregation statistics of the relation in the query,
            declared and counted, keyed by their latent variable.
        """
        statistics = {}
        field_name = self.relation.wrapped_field.name
        definition = FeatureDefinition.nearest_bound_class(domain_class=query._type_)
        if definition is not None and definition.aggregation_features_of_field(
            field_name=field_name
        ):
            statistics = definition.from_instance(
                instance=query.construct_instance()
            ).latent_variable_values(
                field_name=field_name, latent_variables=self.latent_variables
            )
        latent_variable_by_name = {
            variable.name: variable for variable in self.latent_variables
        }
        statistics.update(
            {
                latent_variable_by_name[name]: count
                for name, count in self.relation.counts_of_part_classes(
                    part_classes=self.relation.part_classes_stated_in(query=query)
                ).items()
            }
        )
        return statistics

    def query_shape_of_part(self, *, part: Match) -> Hashable:
        """
        :param part: A query part of the relation.
        :return: What the grounding of the part depends on: its class and the shape of
            its query under the template of that class.
        """
        return part._type_, self.template_of_part_class(
            part_class=part._type_
        ).query_shape(query=part)

    def grounded_templates_of_parts(
        self,
        *,
        parts: list[Match | Any],
        ground: Callable[[Match], CircuitType],
        collection_name: str | None = None,
    ) -> list[GroundedPartTemplate[CircuitType]]:
        """
        :param parts: The query parts, one per child object of the relation.
        :param collection_name: The name of the collection of the parts in the query,
            which names every part that is not a pattern by its position; without it,
            such a part is named by its index alone.
        :param ground: Grounds the template of the class of one query part for it.
        :return: The grounded template of every part. Parts whose queries have the same
            shape share one grounding.
        """
        groundings: dict[Hashable, tuple[CircuitType, str]] = {}
        result = []
        for index, part in enumerate(parts):
            prefix = (
                self._prefix_for_part(part=part, index=index)
                if isinstance(part, Match) or collection_name is None
                else Index._name_of_element_(container_name=collection_name, key=index)
            )
            shape = self.query_shape_of_part(part=part)
            if shape not in groundings:
                groundings[shape] = (ground(part), prefix)
            circuit, grounded_prefix = groundings[shape]
            result.append(
                GroundedPartTemplate(
                    circuit=circuit,
                    grounded_prefix=grounded_prefix,
                    prefix=prefix,
                    template_distribution=self.template_of_part_class(
                        part_class=part._type_
                    ),
                )
            )
        return result

    def variable_of_part(
        self, *, variable: Variable, part: GroundedPartTemplate[Any]
    ) -> Variable:
        """
        :param variable: A variable of the grounded template of a part.
        :param part: The grounded template of the part.
        :return: The variable under the namespace of the part.
        """
        if variable in part.template_distribution.class_probabilistic_circuit.variables:
            return type(variable)(
                name=f"{part.prefix}.{variable.name}", domain=variable.domain
            )
        if part.prefix == part.grounded_prefix:
            return variable
        return type(variable)(
            name=part.prefix + variable.name[len(part.grounded_prefix) :],
            domain=variable.domain,
        )


@dataclass(kw_only=True)
class RelationalProbabilisticCircuit:
    """
    A probabilistic circuit that jointly models a class and its relational structure.
    """

    class_: type | None = field(
        init=False, default=None, metadata=JSONMetadata(serialize=True).as_dict()
    )
    """
    The domain class whose instances this distribution models, set by ``fit``.
    """

    class_probabilistic_circuit: GroundableCircuit | None = None
    """
    The fitted joint distribution over the class's scalar attributes and aggregation
    statistics, populated by ``fit``.

    Its type is the one :attr:`learning_method` fits, and the class circuits of all
    exchangeable templates have the same type.
    """

    collection_distribution_templates: dict[str, CollectionDistributionTemplate] = (
        field(default_factory=dict)
    )
    """
    Mapping from each exchangeable-part field name to its fitted
    ``CollectionDistributionTemplate``.
    """

    monte_carlo_sample_count: int = 10
    """
    Number of Monte-Carlo samples drawn per exchangeable part to integrate out
    aggregation statistics that cannot be determined from the grounding query.

    Must be a positive integer.
    """

    learning_method: LearningMethod = field(default_factory=JointProbabilityTree)
    """
    What the class-level circuit is fitted with.
    """

    part_learning_methods: PartLearningMethods = field(
        default_factory=PartLearningMethods
    )
    """
    What the template distribution of every exchangeable part, nested ones included, is
    fitted with, keyed by attribute accesses on a variable of :attr:`class_`.

    Its default must fit the same circuit type as :attr:`learning_method`.
    """

    schema_information: DataAccessObjectSchema | None = field(init=False, default=None)
    """
    The :class:`~krrood.ormatic.data_access_objects.schema.DataAccessObjectSchema`
    describing the DAO class's columns and relationships.
    """

    feature_extractor: FeatureExtractor | None = field(init=False, default=None)
    """
    Feature extractor built from the training instances.

    ..note::
        Only needed while fitting; grounding derives its aggregation statistics from the
        queried domain object instead, so this stays ``None`` on a deserialized circuit.
    """

    @property
    def position_variables(self) -> list[Symbolic]:
        """
        The variables of the class circuit of the class of the part at every position of
        every relation, which make up the structure of an instance.
        """
        return [
            variable
            for template in self.collection_distribution_templates.values()
            for variable in template.position_variables
        ]

    @property
    def collection_associations(self) -> list[CollectionAssociation]:
        """
        The relations of the class that the circuit models a template of, whose counts
        are variables of the class circuit.
        """
        return [
            template.relation
            for template in self.collection_distribution_templates.values()
        ]

    def models_relation(self, *, owner_class: type | None, relation_name: str) -> bool:
        """
        :param owner_class: A class, or the alternative mapping it is stored through.
        :param relation_name: The name of a field of the class.
        :return: Whether this circuit or a nested template models the structure of the
            field, which it does only if a training instance held a part in it.
        """
        if relation_name in self.collection_distribution_templates and owner_class in (
            self.class_,
            get_alternative_mapping(self.class_),
        ):
            return True
        return any(
            part_template.models_relation(
                owner_class=owner_class, relation_name=relation_name
            )
            for template in self.collection_distribution_templates.values()
            for part_template in template.part_class_templates
        )

    @staticmethod
    def _build_class_dataframe(
        *,
        feature_extractor: FeatureExtractor,
        instances: list[Any],
        dataframe_from_parent: pd.DataFrame | None,
        relations: list[CollectionAssociation],
    ) -> pd.DataFrame:
        """
        Build the preprocessed dataframe used to fit the class-level JPT.

        :param feature_extractor: The extractor used to create and preprocess the
            dataframe.
        :param instances: Training instances to extract features from.
        :param dataframe_from_parent: Pre-built dataframe from a parent fit call, or
            ``None``.
        :param relations: The collection relations of the instances, whose counts of
            part classes and of successions of them, and the class of the part at every
            position, are each a column of their own.
        :return: A preprocessed, column-sorted dataframe ready for JPT training.
        """
        if dataframe_from_parent is not None:
            return dataframe_from_parent
        dataframe = feature_extractor.create_dataframe(instances=instances)
        dataframe = feature_extractor.preprocess_dataframe(dataframe=dataframe)
        for relation in relations:
            position_variables = relation.position_variables_in(instances=instances)
            structure = pd.DataFrame(
                [
                    relation.structure_columns_in(
                        instance=instance, position_variables=position_variables
                    )
                    for instance in instances
                ],
                index=dataframe.index,
                columns=relation.structure_column_names(
                    position_variables=position_variables
                ),
            )
            dataframe = pd.concat([dataframe, structure], axis=1)
        return dataframe.sort_index(axis=1)

    def _build_child_joint_dataframe(
        self,
        *,
        instances: list[Any],
        relation: CollectionAssociation,
        part_class: type,
        aggregation_indices: list[int],
        aggregation_names: list[str],
        child_feature_extractor: FeatureExtractor,
        child_relations: list[CollectionAssociation],
    ) -> pd.DataFrame:
        """
        One row per child object of ``part_class``: the parent's aggregation values,
        then the child's features and the counts of its own parts and of their
        successions. Attributes are named by their access path, the child's statistics
        by the ``_name_`` the template nested below uses.

        :param instances: Training instances from which rows are generated.
        :param relation: The relation holding the child objects.
        :param part_class: The concrete class of the child objects a row is made for.
        :param aggregation_indices: Positions of the declared aggregation features of
            the relation in the feature vector.
        :param aggregation_names: Column names for the aggregation portion of each row.
        :param child_feature_extractor: Feature extractor built from the child
            instances.
        :param child_relations: The collection relations of the child instances, whose
            counts of part classes and of successions of them, and the class of the part
            at every position, are columns of their own.
        :return: A dataframe with one row per child object across all instances.
        """
        child_position_variables = {
            child_relation.wrapped_field.name: child_relation.position_variables_in(
                instances=[
                    child
                    for instance in instances
                    for child in relation.parts_of_class_in(
                        instance=instance, part_class=part_class
                    )
                ]
            )
            for child_relation in child_relations
        }
        rows = []
        for instance in instances:
            feature_vector = self.feature_extractor.apply_mapping(instance=instance)
            aggregation_row = [feature_vector[index] for index in aggregation_indices]
            aggregation_row += list(relation.counts_in(instance=instance).values())
            for child in relation.parts_of_class_in(
                instance=instance, part_class=part_class
            ):
                child_features = child_feature_extractor.apply_mapping(instance=child)
                child_structure = [
                    value
                    for child_relation in child_relations
                    for value in child_relation.structure_columns_in(
                        instance=child,
                        position_variables=child_position_variables[
                            child_relation.wrapped_field.name
                        ],
                    ).values()
                ]
                rows.append(aggregation_row + child_features + child_structure)
        child_aggregation_features = child_feature_extractor.aggregation_features
        child_column_names = [
            (
                feature._name_
                if feature in child_aggregation_features
                else feature.get_clean_name_from_mapped_variable()
            )
            for feature in child_feature_extractor.features
        ] + [
            name
            for child_relation in child_relations
            for name in child_relation.structure_column_names(
                position_variables=child_position_variables[
                    child_relation.wrapped_field.name
                ]
            )
        ]
        dataframe = pd.DataFrame(
            columns=aggregation_names + child_column_names, data=rows
        )
        child_feature_extractor.hold_enumeration_members(
            dataframe=dataframe, column_names=child_column_names
        )
        return dataframe

    def _part_training_table(
        self,
        *,
        relation: CollectionAssociation,
        part_class: type,
        instances: list[Any],
    ) -> PartTrainingTable:
        """
        :param relation: The relation holding the parts.
        :param part_class: The concrete class of the parts the table is made of.
        :param instances: Training instances.
        :return: The parts of that class of every instance, one row each, paired with
            their instance's aggregation statistics of the relation, as the template of
            the class is fitted on them.
        """
        relation_name = relation.wrapped_field.name
        aggregation_functions = self.feature_extractor.exchangeable_features.get(
            relation_name, []
        )
        aggregation_indices = [
            next(
                index
                for index, feature in enumerate(self.feature_extractor.features)
                if feature is aggregation_function
            )
            for aggregation_function in aggregation_functions
        ]
        aggregation_names = [
            function._name_ for function in aggregation_functions
        ] + relation.count_names
        parts_of_instances = [
            relation.parts_of_class_in(instance=instance, part_class=part_class)
            for instance in instances
        ]
        part_instances = list(itertools.chain.from_iterable(parts_of_instances))
        child_relations = CollectionAssociation.relations_holding_parts(
            owner_class=part_class,
            instances=part_instances,
        )
        rows = self._build_child_joint_dataframe(
            instances=instances,
            relation=relation,
            part_class=part_class,
            aggregation_indices=aggregation_indices,
            aggregation_names=aggregation_names,
            child_feature_extractor=FeatureExtractor.from_instances(
                instances=part_instances,
                relation_field_names=CollectionAssociation.names_of_one_part_relations(
                    relations=child_relations
                ),
            ),
            child_relations=child_relations,
        )
        return PartTrainingTable(
            part_instances=part_instances,
            rows=rows,
            aggregation_names=aggregation_names,
            example_positions=[
                position
                for position, parts in enumerate(parts_of_instances)
                for _ in parts
            ],
        )

    def training_tables(self, *, instances: list[Any]) -> RelationalTrainingTables:
        """
        :param instances: The instances the circuit was fitted on.
        :return: The tables the circuit is fitted on: one row per instance for the class
            circuit, and one row per part for each part's template.
        :raises CircuitNotFittedError: If the circuit has not been fitted.
        :raises SeveralPartClassesError: If the parts of a relation are of several
            concrete classes, which have no single table.
        """
        if self.feature_extractor is None:
            raise CircuitNotFittedError()
        return RelationalTrainingTables(
            example_rows=self._build_class_dataframe(
                feature_extractor=self.feature_extractor,
                instances=instances,
                dataframe_from_parent=None,
                relations=self.collection_associations,
            ),
            part_tables={
                exchangeable_part: self._part_training_table(
                    relation=template.relation,
                    part_class=template.template_distribution.class_,
                    instances=instances,
                )
                for exchangeable_part, template in self.collection_distribution_templates.items()
            },
        )

    def _fit_exchangeable_part(
        self,
        *,
        relation: CollectionAssociation,
        instances: list[Any],
    ) -> CollectionDistributionTemplate:
        """
        Fit a :class:`CollectionDistributionTemplate` for one exchangeable part: one
        :class:`RelationalProbabilisticCircuit` per concrete class of its parts, on
        their attributes and the parent's aggregation statistics, which are the latent
        variables all of them share.

        :param relation: The relation whose parts are used to fit the template.
        :param instances: Training instances whose children are used to fit the
            template.
        :return: A fitted ``CollectionDistributionTemplate`` for the given part.
        """
        relation_name = relation.wrapped_field.name
        part_tables = [
            self._part_training_table(
                relation=relation, part_class=part_class, instances=instances
            )
            for part_class in relation.part_classes
        ]
        aggregation_names = part_tables[0].aggregation_names
        latent_variables = [
            inferred.variable
            for inferred in infer_variables_from_dataframe(
                pd.concat(
                    [table.rows[aggregation_names] for table in part_tables],
                    ignore_index=True,
                )
            )
        ]
        part_class_templates = []
        for part_table in part_tables:
            part_class_template = RelationalProbabilisticCircuit(
                learning_method=copy.deepcopy(
                    self.part_learning_methods.method_of_path(path=relation_name)
                ),
                part_learning_methods=self.part_learning_methods.nested_methods(
                    part=relation_name
                ),
            )
            part_class_template.fit(
                instances=part_table.part_instances,
                dataframe_from_parent=part_table.rows,
            )
            part_circuit_type = type(part_class_template.class_probabilistic_circuit)
            if part_circuit_type is not type(self.class_probabilistic_circuit):
                raise MixedCircuitTypesError(
                    class_=self.class_,
                    exchangeable_part=relation_name,
                    class_circuit_type=type(self.class_probabilistic_circuit),
                    part_circuit_type=part_circuit_type,
                )
            part_class_templates.append(part_class_template)
        return CollectionDistributionTemplate(
            relation=relation,
            part_class_templates=part_class_templates,
            latent_variables=latent_variables,
            maximum_number_of_parts=relation.maximum_number_of_parts(
                instances=instances
            ),
        )

    @staticmethod
    def _class_of(*, instances: list[Any], class_: type | None) -> type:
        """
        :param instances: Training instances.
        :param class_: The class the circuit models, or ``None`` for the lowest common
            superclass of the instances in their method resolution orders.
        :return: The class the circuit models.
        """
        if class_ is None:
            class_ = common_base_class([type(instance) for instance in instances])
            if class_ is None:
                raise NoCommonSuperclassError(
                    classes=sorted({type(instance) for instance in instances}, key=str)
                )
        for instance in instances:
            if not isinstance(instance, class_):
                raise InstanceNotOfClassError(
                    class_=class_, instance_class=type(instance)
                )
        return class_

    def fit(
        self,
        *,
        instances: list[Any],
        class_: type | None = None,
        dataframe_from_parent: pd.DataFrame | None = None,
    ) -> RelationalProbabilisticCircuit:
        """
        Fit the relational probabilistic circuit from a list of domain objects: the
        class circuit with :attr:`learning_method`, and one
        :class:`CollectionDistributionTemplate` per relation of the class
        (:meth:`CollectionAssociation.relations_holding_parts`).

        :param instances: Training instances.
        :param class_: The class the circuit models, or ``None`` for the lowest common
            superclass of the instances.
        :param dataframe_from_parent: Pre-built dataframe supplied by a parent
            ``_fit_exchangeable_part`` call. When provided, feature extraction and
            preprocessing are skipped.
        :return:``self``, to allow chaining.
        :raises NoCommonSuperclassError: If ``class_`` is not given and the instances
            share no superclass but ``object``.
        :raises InstanceNotOfClassError: If an instance is not of ``class_``.
        """
        self.class_ = self._class_of(instances=instances, class_=class_)
        relations = CollectionAssociation.relations_holding_parts(
            owner_class=self.class_,
            instances=instances,
        )
        self.feature_extractor = FeatureExtractor.from_instances(
            instances=instances,
            relation_field_names=CollectionAssociation.names_of_one_part_relations(
                relations=relations
            ),
        )
        class_dataframe = self._build_class_dataframe(
            feature_extractor=self.feature_extractor,
            instances=instances,
            dataframe_from_parent=dataframe_from_parent,
            relations=relations,
        )
        position_variables = {
            variable.name: variable
            for relation in relations
            for variable in relation.position_variables_in(instances=instances)
        }
        variables = [
            (
                replace(inferred, variable=position_variables[inferred.variable.name])
                if inferred.variable.name in position_variables
                else inferred
            )
            for inferred in infer_variables_from_dataframe(class_dataframe)
        ]
        self.class_probabilistic_circuit = self.learning_method.fit(
            data=class_dataframe, variables=variables
        )
        self.schema_information = get_dao_schema(
            get_data_access_object_class(type(instances[0]))
        )
        unknown_parts = {
            path.split(".")[0] for path in self.part_learning_methods.methods_by_path
        } - {relation.wrapped_field.name for relation in relations}
        if unknown_parts:
            raise UnknownExchangeablePartsError(
                class_=self.class_, parts=sorted(unknown_parts)
            )
        for relation in relations:
            self.collection_distribution_templates[relation.wrapped_field.name] = (
                self._fit_exchangeable_part(relation=relation, instances=instances)
            )
        return self

    def query_shape(self, *, query: Match) -> Hashable:
        """
        :param query: A query this circuit is grounded for.
        :return: What the structure of the grounding depends on: the aggregation
            statistics and query parts of every collection relation. Queries of the
            same shape are grounded into circuits that differ only in the names of their
            variables and, for sampled statistics, in the samples.
        """
        return tuple(
            (
                exchangeable_part_name,
                frozenset(template.aggregation_statistic_values(query=query).items()),
                tuple(
                    template.query_shape_of_part(part=part)
                    for part in template.relation.stated_parts_in(query=query)
                ),
            )
            for exchangeable_part_name, template in self.collection_distribution_templates.items()
        )

    def ground(
        self,
        *,
        query: Match,
        grounding_mode: GroundingMode = GroundingMode.SAMPLED,
    ) -> GroundableCircuit:
        """
        Ground the relational circuit for a specific query, in the circuit type it was
        fitted in.

        :param query: An underspecified, resolved query instance whose structure
            determines which parts are grounded and how many child objects each
            collection relation contains.
        :param grounding_mode: How to treat aggregation latents the query leaves
            undetermined. See :class:`GroundingMode`.
        :return: A circuit over all variables implied by the query.
        :raises CircuitNotFittedError: If ``ground`` is called before ``fit``.
        """
        return self.grounding(grounding_mode=grounding_mode).ground(query=query)

    def grounding(
        self, *, grounding_mode: GroundingMode = GroundingMode.SAMPLED
    ) -> RelationalGrounding:
        """
        :param grounding_mode: How to treat aggregation latents a query leaves
            undetermined.
        :return: What grounds this circuit in the circuit type it was fitted in.
        """
        return RelationalGrounding(
            relational_circuit=self, grounding_mode=grounding_mode
        )
