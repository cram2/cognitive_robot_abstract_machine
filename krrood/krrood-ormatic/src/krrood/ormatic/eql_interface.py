"""
Translation of EQL queries into SQLAlchemy selections over the ORM's data access
objects.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing_extensions import Callable, Any, Iterable
import operator

import sqlalchemy.inspection
from sqlalchemy import (
    and_,
    or_,
    select,
    Select,
    func,
    literal,
    case,
    not_ as sa_not,
    exists as sqlalchemy_exists,
    ColumnElement,
)
from sqlalchemy.orm import ColumnProperty, Session, aliased, sessionmaker

from krrood.entity_query_language.query.query import (
    Query,
    Entity,
    SetOf,
    UnificationDict,
)
from krrood.entity_query_language.backends import SelectiveBackend
from krrood.entity_query_language.query.operations import Where
from krrood.entity_query_language.query.quantifiers import ResultQuantifier, An, The
from krrood.entity_query_language.operators.core_logical_operators import AND, OR, Not
from krrood.entity_query_language.operators.logical_quantifiers import (
    Exists as EQLExists,
)
from krrood.entity_query_language.core.base_expressions import (
    HasExpression,
    SymbolicExpression,
)
from krrood.entity_query_language.core.variable import Variable, Literal
from krrood.entity_query_language.core.mapped_variable import Attribute
from krrood.entity_query_language.operators.comparator import Comparator
from krrood.entity_query_language.operators.aggregators import (
    Aggregator,
    CountAll,
    Count,
    Max,
    Min,
    Sum,
    Average,
)

from krrood.entity_query_language.operators.conditionals import CaseWhen
from krrood.exceptions import DataclassException
from krrood.ormatic.data_access_objects.relationships import (
    RelationshipInformationKey,
)
from krrood.ormatic.data_access_objects.schema import get_dao_schema
from krrood.ormatic.data_access_objects.stored_object_row import StoredObjectColumn
from krrood.ormatic.stored_object import StoredObjectDAO
from krrood.ormatic.data_access_objects.helper import (
    get_data_access_object_class,
    get_mapping_data_access_object_class,
    get_part_class,
)
from krrood.ormatic.exceptions import (
    NoDAOFoundForTypeError,
    NoDAOFoundForSelectionError,
    UnsupportedResultLoadingError,
)
from krrood.ormatic.result_loading import (
    RelationshipLoading,
    ResultContent,
    ResultLoading,
    SelectedObjectRestriction,
)


@dataclass(kw_only=True)
class EQLTranslationError(DataclassException):
    """
    Base class for errors raised when an EQL expression cannot be translated into
    SQLAlchemy.
    """

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class UnsupportedQueryTypeError(EQLTranslationError, TypeError):
    """
    Raised when an EQL expression node has no SQLAlchemy translation.
    """

    query: SymbolicExpression
    """
    The EQL expression node whose type is not supported.
    """

    def error_message(self) -> str:
        return f"Unsupported query type: {type(self.query)}"

    def suggest_correction(self) -> str:
        return (
            "Express the query using supported constructs: entity() or set_of() combined "
            "with where(), and(), or(), not(), exists(), comparators or aggregators."
        )


@dataclass(kw_only=True)
class UnsupportedNestedQueryError(EQLTranslationError, TypeError):
    """
    Raised when a query selected by another query, such as the query of a match wrapped
    in ``entity()``, states a modifier its translation would lose.
    """

    query: Entity
    """
    The selected query whose modifiers cannot be translated.
    """

    def error_message(self) -> str:
        return (
            f"The selected query {self.query} states a limit, an order, a grouping, "
            f"a having clause, distinct results or a quantifier other than an()."
        )

    def suggest_correction(self) -> str:
        """
        Overrides :meth:`EQLTranslationError.suggest_correction` to move the modifiers
        to the outer query.
        """
        return "State these modifiers on the outer query instead of the selected one."


@dataclass(kw_only=True)
class UnsupportedOperatorError(EQLTranslationError, TypeError):
    """
    Raised when an EQL operator has no SQLAlchemy translation.
    """

    operation: Callable[[Any, Any], bool]
    """
    The operator callable that could not be mapped to a SQLAlchemy expression.
    """

    def error_message(self) -> str:
        return f"Unsupported operator: {self.operation}"

    def suggest_correction(self) -> str:
        return (
            "Use one of the supported operators: ==, !=, >, <, >=, <=, contains or in_."
        )


@dataclass(kw_only=True)
class UnsupportedQuantifierError(EQLTranslationError, TypeError):
    """
    Raised when an EQL result quantifier cannot be evaluated.
    """

    quantifier_type: type[ResultQuantifier]
    """
    The result-quantifier kind that has no evaluation strategy.
    """

    def error_message(self) -> str:
        return f"Unsupported quantifier: {self.quantifier_type}"

    def suggest_correction(self) -> str:
        return "Wrap the query in a supported quantifier: an() or the()."


@dataclass(kw_only=True)
class AttributeResolutionError(EQLTranslationError, ValueError):
    """
    Base class for errors raised when an EQL attribute chain cannot be resolved to a
    column.
    """


@dataclass(kw_only=True)
class AttributeChainRootHasNoTypeError(AttributeResolutionError):
    """
    Raised when the root of an attribute chain carries no python type to resolve a DAO
    from.
    """

    attribute: Attribute
    """
    The attribute chain whose root variable has no associated class.
    """

    def error_message(self) -> str:
        return (
            f"Attribute chain {self.attribute} has a root that does not carry a class."
        )

    def suggest_correction(self) -> str:
        return "Create the root variable with an explicit type, e.g. variable(type_=YourClass)."


@dataclass(kw_only=True)
class DAOAttributeResolutionError(AttributeResolutionError):
    """
    Base class for attribute resolution errors that reference a specific DAO attribute.
    """

    dao_class: type
    """
    The DAO class involved in the failed resolution.
    """

    attribute_name: str
    """
    The attribute name that could not be resolved on the DAO class.
    """

    def mapped_column_names(self) -> list[str]:
        """
        :return: The names of all columns mapped on the DAO class.
        """
        return sorted(sqlalchemy.inspection.inspect(self.dao_class).columns.keys())

    def mapped_relationship_names(self) -> list[str]:
        """
        :return: The names of all relationships mapped on the DAO class.
        """
        return sorted(
            sqlalchemy.inspection.inspect(self.dao_class).relationships.keys()
        )


@dataclass(kw_only=True)
class MissingRelationshipError(DAOAttributeResolutionError):
    """
    Raised when an attribute chain hop expects a relationship the DAO does not define.
    """

    def error_message(self) -> str:
        return f"No relationship '{self.attribute_name}' found on {self.dao_class.__name__}."

    def suggest_correction(self) -> str:
        relationships = self.mapped_relationship_names()
        if not relationships:
            return f"{self.dao_class.__name__} maps no relationships to traverse."
        return f"Traverse one of the relationships on {self.dao_class.__name__}: {', '.join(relationships)}."


@dataclass(kw_only=True)
class NonRelationshipInChainError(DAOAttributeResolutionError):
    """
    Raised when a non-final attribute in a chain is a plain column rather than a
    relationship.
    """

    def error_message(self) -> str:
        return (
            f"Attribute '{self.attribute_name}' on {self.dao_class.__name__} is not a "
            f"relationship but the attribute chain continues."
        )

    def suggest_correction(self) -> str:
        relationships = self.mapped_relationship_names()
        if not relationships:
            return (
                f"End the chain at '{self.attribute_name}'; {self.dao_class.__name__} "
                f"maps no relationships to traverse further."
            )
        return (
            f"End the chain at '{self.attribute_name}', or continue through one of the "
            f"relationships on {self.dao_class.__name__}: {', '.join(relationships)}."
        )


@dataclass(kw_only=True)
class MissingColumnError(DAOAttributeResolutionError):
    """
    Raised when the leaf of an attribute chain is not a column on the DAO.
    """

    def error_message(self) -> str:
        return f"Column '{self.attribute_name}' not found on {self.dao_class.__name__}."

    def suggest_correction(self) -> str:
        return f"Use one of the columns on {self.dao_class.__name__}: {', '.join(self.mapped_column_names())}."


@dataclass(kw_only=True)
class EmptyAttributeChainError(AttributeResolutionError):
    """
    Raised when an attribute chain yields no attribute names to walk.
    """

    dao_class: type
    """
    The DAO class the empty chain started from.
    """

    attribute_names: list[str]
    """
    The (empty) list of attribute names collected from the chain.
    """

    def error_message(self) -> str:
        return (
            f"Attribute chain on {self.dao_class.__name__} produced no resolvable "
            f"attributes (names: {self.attribute_names})."
        )


@dataclass(kw_only=True)
class VariableTypeExtractor:
    """
    Extracts underlying Variable and its python type from a leaf-like node.
    """

    def extract(self, *, node: Any) -> tuple[Variable | None, type | None]:
        """
        Extract variable and type from a node.

        :param node: The node to extract from
        :return: Tuple of (variable, type)
        """
        if isinstance(node, Variable):
            return node, node._type_

        if hasattr(node, "_var_"):
            var = node._var_
            if isinstance(var, Variable):
                return var, var._type_

        node_type = node._type_
        return None, node_type


@dataclass(kw_only=True)
class AttributeChainResolver:
    """
    Resolves attribute chains for EQL Attribute expressions.
    """

    def extract_leaf_variable(self, *, attribute: Attribute) -> Any:
        """
        Extract the leaf variable from an attribute chain.

        :param attribute: The attribute to extract from
        :return: The leaf variable or node
        """
        extractor = VariableTypeExtractor()
        node = attribute
        while isinstance(node, Attribute):
            node = node._child_
        var, _ = extractor.extract(node=node)
        return var or node

    def extract_base_dao(self, *, attribute: Attribute) -> type | None:
        """
        Extract the base DAO class from an attribute chain.

        :param attribute: The attribute to extract from
        :return: The DAO class or None
        """
        extractor = VariableTypeExtractor()
        node = attribute
        while isinstance(node, Attribute):
            node = node._child_
        _, node_type = extractor.extract(node=node)
        return (
            get_mapping_data_access_object_class(node_type)
            if node_type is not None
            else None
        )


@dataclass(kw_only=True)
class RelationshipResolver:
    """
    Resolves relationships and foreign keys for DAO classes.
    """

    def resolve_relationship_and_foreign_key(
        self, *, dao_class: type, attribute_name: str
    ) -> tuple[Any, Any]:
        """
        Resolve the relationship and foreign key column for a DAO attribute.

        :param dao_class: The DAO class
        :param attribute_name: The attribute name
        :return: Tuple of (relationship, foreign_key_column)
        """
        mapper = sqlalchemy.inspection.inspect(dao_class)
        relationship = self._find_relationship(
            mapper=mapper, attribute_name=attribute_name
        )

        if relationship is None:
            return None, None

        local_column = next(iter(relationship.local_columns))
        foreign_key_column = getattr(dao_class, local_column.key)
        return relationship, foreign_key_column

    def _find_relationship(self, *, mapper: Any, attribute_name: str) -> Any:
        """
        Find a relationship by name in a mapper or aliased mapper.

        :param mapper: The SQLAlchemy mapper or alias inspection
        :param attribute_name: The attribute name to find
        :return: The relationship or None
        """
        # Support both Mapper and AliasedInsp from sqlalchemy.inspection.inspect()
        relationships = None
        if hasattr(mapper, "relationships"):
            relationships = mapper.relationships
        elif hasattr(mapper, "mapper") and hasattr(mapper.mapper, "relationships"):
            relationships = mapper.mapper.relationships
        else:
            return None

        relationship = relationships.get(attribute_name)
        if relationship is not None:
            return relationship

        for rel in relationships:
            if rel.key == attribute_name:
                return rel

        return None


@dataclass(kw_only=True)
class OperatorMapper:
    """
    Maps EQL operators to SQLAlchemy expressions.
    """

    def map_comparison_operator(self, *, operation: Any, left: Any, right: Any) -> Any:
        """
        Map a comparison operator to a SQLAlchemy expression.

        :param operation: The operator
        :param left: Left operand
        :param right: Right operand
        :return: SQLAlchemy expression
        """
        operator_name = operation.__name__

        if operation is operator.eq or operator_name == "eq":
            return left == right
        if operation is operator.gt or operator_name == "gt":
            return left > right
        if operation is operator.lt or operator_name == "lt":
            return left < right
        if operation is operator.ge or operator_name == "ge":
            return left >= right
        if operation is operator.le or operator_name == "le":
            return left <= right
        if operation is operator.ne or operator_name == "ne":
            return left != right

        raise UnsupportedOperatorError(operation=operation)

    def map_contains_operator(self, *, operation: Any, left: Any, right: Any) -> Any:
        """
        Map a contains operator to a SQLAlchemy expression.

        :param operation: The operator
        :param left: Left operand
        :param right: Right operand
        :return: SQLAlchemy expression
        """
        operator_name = operation.__name__
        is_negated = operator_name == "not_contains"

        if isinstance(left, (list, tuple, set)):
            expression = right.in_(left)
        elif isinstance(right, (list, tuple, set)):
            expression = left.in_(right)
        elif isinstance(left, str) and not isinstance(right, str):
            expression = func.instr(literal(left), right) > 0
        elif not isinstance(left, str) and isinstance(right, str):
            if hasattr(left, "contains"):
                expression = left.contains(right)
            else:
                expression = left.like("%" + right + "%")
        elif isinstance(left, str) and isinstance(right, str):
            expression = literal(right in left)
        else:
            expression = func.instr(left, right) > 0

        return sa_not(expression) if is_negated else expression


@dataclass(kw_only=True)
class DomainValueExtractor:
    """
    Extracts values from EQL Variable/Literal domains.
    """

    session: Session

    def extract_from_literal(self, *, literal_node: Literal) -> Any:
        """
        Extract values from a Literal node.

        :param literal_node: The Literal node
        :return: The extracted value(s)
        """
        if not hasattr(literal_node, "_domain_"):
            return (
                literal_node.value if hasattr(literal_node, "value") else literal_node
            )

        values = [value for value in literal_node._values_domain_.listed_values]

        if len(values) > 1:
            return values
        if len(values) == 1:
            single_value = values[0]
            if isinstance(single_value, (list, tuple, set)):
                return single_value
            return single_value

        return literal_node.value if hasattr(literal_node, "value") else literal_node

    def extract_from_variable(self, *, variable: Variable) -> Any:
        """
        Extract a value from a Variable domain.

        :param variable: The Variable
        :return: The extracted value
        """
        if not hasattr(variable, "_domain_"):
            return variable.value if hasattr(variable, "value") else variable

        try:
            sample = next(iter(variable._values_domain_.listed_values)).value
        except (StopIteration, AttributeError):
            return variable.value if hasattr(variable, "value") else variable

        if isinstance(variable, Literal):
            return sample

        dao_class = get_data_access_object_class(type(sample))
        if dao_class is None:
            return sample

        if isinstance(sample, dao_class):
            return sample.id if hasattr(sample, "id") else sample

        return self._resolve_dao_instance(sample=sample, dao_class=dao_class)

    def _resolve_dao_instance(self, *, sample: Any, dao_class: type) -> Any:
        """
        Resolve a DAO instance from a sample entity.

        :param sample: The sample entity
        :param dao_class: The DAO class
        :return: The DAO id or the sample itself
        """
        filters = {}
        if hasattr(sample, "id_"):
            filters["id_"] = sample.id_
        elif hasattr(sample, "name"):
            filters["name"] = sample.name

        if filters:
            dao_instance = self.session.query(dao_class).filter_by(**filters).first()
            if dao_instance is not None:
                return dao_instance.id if hasattr(dao_instance, "id") else dao_instance

        return sample


@dataclass(kw_only=True)
class JoinManager:
    """
    Manages JOIN operations for the EQL translator.

    Tracks both which relationship paths have been joined and the SQLAlchemy alias used
    for each path so that downstream column references can bind to the correct FROM
    element without triggering implicit joins.
    """

    aliases_by_path: dict[tuple[type, str], Any] = field(default_factory=dict)
    joined_tables: set[type] = field(default_factory=set)

    def add_path_join(
        self, *, dao_class: type, attribute_name: str, alias: Any
    ) -> None:
        """
        Register a path-based JOIN and its alias.

        :param dao_class: The DAO class
        :param attribute_name: The attribute name
        :param alias: The SQLAlchemy aliased entity used for the join
        """
        self.aliases_by_path[(dao_class, attribute_name)] = alias

    def is_path_joined(self, *, dao_class: type, attribute_name: str) -> bool:
        """
        Check if a path has already been joined.

        :param dao_class: The DAO class
        :param attribute_name: The attribute name
        :return: True if already joined
        """
        return (dao_class, attribute_name) in self.aliases_by_path

    def get_alias_for_path(self, *, dao_class: type, attribute_name: str) -> Any:
        """
        Get the alias associated with a previously joined path.
        """
        return self.aliases_by_path.get((dao_class, attribute_name))

    def add_table_join(self, *, dao_class: type) -> None:
        """
        Register a table-level JOIN.

        :param dao_class: The DAO class
        """
        self.joined_tables.add(dao_class)

    def is_table_joined(self, *, dao_class: type) -> bool:
        """
        Check if a table has already been joined.

        :param dao_class: The DAO class
        :return: True if already joined
        """
        return dao_class in self.joined_tables


@dataclass(kw_only=True)
class EQLTranslator:
    """
    Translate an EQL query into an SQLAlchemy query.
    """

    eql_query: Query
    session: Session

    sql_query: Select | None = None
    join_manager: JoinManager = field(default_factory=JoinManager)
    result_loading: ResultLoading = field(default_factory=ResultLoading)
    """
    How the evaluation loads the objects the query selects.
    """

    ordering_column: ColumnElement | None = None
    """
    The column the translated query orders by, without its direction.
    """

    @property
    def quantifier_type(self) -> type[ResultQuantifier]:
        """
        :return: The result-quantifier kind (``An`` / ``The``) requested by the query.
        """
        return self.eql_query._quantifier_builder_.type

    @property
    def select_like(self) -> Query:
        """
        Get the select-like expression from the query.
        """
        return self.eql_query

    @property
    def root_condition(self) -> SymbolicExpression:
        """
        Get the root condition from the query.
        """
        return self.eql_query._conditions_root_

    @staticmethod
    def _require_dao_class(*, domain_type: type) -> type:
        """
        Resolve the DAO class for a domain type, raising when none exists.

        :param domain_type: The domain type whose DAO is required.
        :raises NoDAOFoundForTypeError: When the type has no associated DAO.
        """
        dao_class = get_mapping_data_access_object_class(domain_type)
        if dao_class is None:
            raise NoDAOFoundForTypeError(obj=domain_type)
        return dao_class

    def translate(self) -> None:
        if isinstance(self.eql_query, Entity):
            self._translate_entity()
        elif isinstance(self.eql_query, SetOf):
            self._translate_set_of()
        else:
            raise UnsupportedQueryTypeError(query=self.eql_query)

    def _translate_entity(self) -> None:
        """
        Translate the EQL query to SQL.
        """
        selected = self.select_like.selected_variable
        if isinstance(selected, Entity):
            self._translate_entity_from_selected_query(query=selected)
        elif isinstance(selected, Attribute):
            self._translate_entity_from_attribute(attribute=selected)
        else:
            selected_dao = self._require_dao_class(domain_type=selected._type_)
            self.sql_query = select(selected_dao)
            self._apply_clauses()
            # objects of an open class may be primarily another class, which only the
            # table of every stored object can load
            if get_part_class(selected._type_) is not None:
                self.sql_query = self.sql_query.join(
                    StoredObjectDAO,
                    StoredObjectDAO.database_id == selected_dao.database_id,
                ).with_only_columns(StoredObjectDAO, maintain_column_froms=True)
            return
        self._apply_clauses()

    def _translate_entity_from_selected_query(self, *, query: Entity) -> None:
        """
        Translate ``entity(query)``, such as ``entity(a(Drawer)(body=a(Body)()))``, into
        the selection of *query* restricted by its conditions.

        :param query: The query the outer query selects.
        :raises UnsupportedNestedQueryError: When *query* states a modifier besides its
            conditions.
        """
        if (
            query._limit_ is not None
            or query._ordered_by_builder_ is not None
            or query._grouped_by_builder_ is not None
            or query._having_builder_ is not None
            or query._distinct_on
            or (
                query._quantifier_builder_ is not None
                and not issubclass(query._quantifier_builder_.type, An)
            )
        ):
            raise UnsupportedNestedQueryError(query=query)
        selected_query_translator = EQLTranslator(
            eql_query=query, session=self.session, join_manager=self.join_manager
        )
        selected_query_translator.translate()
        self.sql_query = selected_query_translator.sql_query

    def _translate_entity_from_attribute(self, *, attribute: Attribute) -> None:
        """
        Translate ``entity(n.attr1.attr2...)`` when the selected variable is an
        attribute chain.

        Walks every hop in the chain from the root DAO outward, building JOIN clauses
        via :meth:`_apply_relationship_join` so that path tracking is consistent with
        subsequent WHERE clause translations that traverse the same chain.

        :param attribute: The outermost :class:`Attribute` node used as selected
            variable.
        :raises NoDAOFoundForTypeError: When the root variable type has no DAO.
        :raises MissingRelationshipError: When any hop in the chain is not a
            relationship.
        """
        attribute_names = self._collect_attribute_chain(query=attribute)
        base_class = self._extract_base_class(query=attribute)
        current_dao = self._require_dao_class(domain_type=base_class)

        rel_resolver = RelationshipResolver()
        self.sql_query = select(current_dao)

        for attr_name in attribute_names:
            mapper = sqlalchemy.inspection.inspect(current_dao)
            relationship = rel_resolver._find_relationship(
                mapper=mapper, attribute_name=attr_name
            )
            if relationship is None:
                raise MissingRelationshipError(
                    dao_class=current_dao, attribute_name=attr_name
                )
            alias = self._apply_relationship_join(
                dao_class=current_dao,
                attribute_name=attr_name,
                relationship=relationship,
            )
            current_dao = alias or relationship.entity.class_

        self.sql_query = self.sql_query.with_only_columns(current_dao)

    def _translate_set_of(self) -> None:
        """
        Translate logic for set_of() queries.

        Supports two cases:

        Case 1 — Attribute variables:

        .. code-block:: python

            b = variable(type_=Body, domain=[])
            query = an(set_of(b.size, b.name))
            # → SELECT size, name FROM BodyDAO

        Case 2 — Entity variables:

        .. code-block:: python

            C = variable(Container, domain=world.bodies)
            H = variable(Handle, domain=world.bodies)
            query = an(set_of(C, H).where(C == FC.parent))
            # → SELECT ContainerDAO.*, HandleDAO.* FROM ... JOIN ...
        """
        selected = self.select_like._selected_variables_

        all_variables = all(
            isinstance(v, Variable) and not isinstance(v, Attribute) for v in selected
        )

        if all_variables:
            dao_classes = [
                self._require_dao_class(domain_type=var._type_) for var in selected
            ]
            self.sql_query = select(*dao_classes)
        else:
            base_dao = None
            for var in selected:
                base_dao = self._extract_dao_from_expression(expression=var)
                if base_dao is not None:
                    break

            if base_dao is None:
                base_dao = self._extract_dao_from_where_clause()
            if base_dao is None:
                raise NoDAOFoundForSelectionError(obj=selected)

            self.sql_query = select(base_dao)
            columns = [
                self._translate_comparator_operand(operand=var) for var in selected
            ]
            self.sql_query = self.sql_query.with_only_columns(*columns)

        self._apply_clauses()

    def _extract_dao_from_expression(self, *, expression: Any) -> type | None:
        """
        Extract the base DAO class from an expression node.

        Handles Attribute chains and CaseWhen nodes.
        """
        if isinstance(expression, Attribute):
            resolver = AttributeChainResolver()
            return resolver.extract_base_dao(attribute=expression)
        if isinstance(expression, CaseWhen):
            return self._extract_dao_from_expression(expression=expression.then_value)
        if isinstance(expression, Aggregator):
            if hasattr(expression, "_child_"):
                return self._extract_dao_from_expression(expression=expression._child_)
        return None

    def _extract_dao_from_where_clause(self) -> type | None:
        """
        Extract a base DAO class by scanning the WHERE clause for variable types.

        Used as a fallback when the selected expressions (e.g. ``count_all()``) carry no
        DAO information of their own.

        :return: The first DAO class found in the WHERE clause, or None.
        """
        if self.eql_query._where_expression_ is None:
            return None
        return self._find_dao_in_expression(
            expression=self.eql_query._where_expression_
        )

    def _find_dao_in_expression(self, *, expression: Any) -> type | None:
        """
        Recursively walk an EQL expression tree to find the first DAO-bearing variable.

        :param expression: The EQL expression node to search.
        :return: The first DAO class found, or None.
        """
        if isinstance(expression, Attribute):
            return AttributeChainResolver().extract_base_dao(attribute=expression)
        if isinstance(expression, Variable) and not isinstance(expression, Literal):
            dao = get_mapping_data_access_object_class(expression._type_)
            if dao is not None:
                return dao
        for child_attribute in (
            "_child_",
            "left",
            "right",
            "condition",
            "then_value",
            "else_value",
        ):
            child = getattr(expression, child_attribute, None)
            if child is not None:
                result = self._find_dao_in_expression(expression=child)
                if result is not None:
                    return result
        if hasattr(expression, "_children_"):
            for child in expression._children_:
                result = self._find_dao_in_expression(expression=child)
                if result is not None:
                    return result
        return None

    def _apply_clauses(self) -> None:
        """
        Apply WHERE, GROUP BY, HAVING, ORDER BY and LIMIT to the SQL query.
        """
        if self.eql_query._where_expression_ is not None:
            conditions = self.translate_query(query=self.eql_query._where_expression_)
            if conditions is not None:
                self.sql_query = self.sql_query.where(conditions)

        if self.eql_query._grouped_by_builder_ is not None:
            columns = [
                self.translate_attribute(query=var)
                for var in self.eql_query._grouped_by_builder_.variables_to_group_by
                if isinstance(var, Attribute)
            ]
            if columns:
                self.sql_query = self.sql_query.group_by(*columns)

        if self.eql_query._having_builder_ is not None:
            having = self.translate_query(
                query=self.eql_query._having_builder_.conditions_expression
            )
            if having is not None:
                self.sql_query = self.sql_query.having(having)

        if self.eql_query._ordered_by_builder_ is not None:
            ordered_by_variable = self.eql_query._ordered_by_builder_.variable
            if isinstance(ordered_by_variable, Attribute):
                self.ordering_column = self.translate_attribute(
                    query=ordered_by_variable
                )
            else:
                self.ordering_column = self._translate_comparator_operand(
                    operand=ordered_by_variable
                )
            self.sql_query = self.sql_query.order_by(
                self.ordering_column.desc()
                if self.eql_query._ordered_by_builder_.descending
                else self.ordering_column
            )

        if self.eql_query._limit_ is not None:
            self.sql_query = self.sql_query.limit(self.eql_query._limit_)

        if self.eql_query._distinct_on:
            self.sql_query = self.sql_query.distinct()

    def evaluate(self) -> list[Any]:
        """
        Evaluate the translated SQL query.

        For entity() queries, returns what :attr:`result_loading` asks for of every
        selected object. For set_of() queries with multiple variables, returns a list of
        dicts mapping each EQL variable to its corresponding DAO object.

        :return: Query results
        """
        with self.result_loading.create_evaluation_context(session=self.session):
            if isinstance(self.select_like, SetOf):
                return self._evaluate_set_of()
            return self._evaluate_entity()

    def _evaluate_entity(self) -> list[Any]:
        """
        :return: What :attr:`result_loading` asks for of every object an entity() query
            selects, in its order.
        """
        if not issubclass(self.quantifier_type, (The, An)):
            raise UnsupportedQuantifierError(quantifier_type=self.quantifier_type)
        if self.result_loading.loads_selected_rows:
            bound_query = self.session.scalars(
                self.sql_query.options(
                    *self._build_loader_options_of_selected_classes()
                )
            )
            if issubclass(self.quantifier_type, The):
                return self._object_daos(results=[bound_query.one()])
            return self._object_daos(results=bound_query.all())
        selection = self._select_ids_and_types()
        rows = self.session.execute(selection)
        if issubclass(self.quantifier_type, The):
            selected_objects = [rows.one()]
        else:
            selected_objects = list(rows.all())
        if self.result_loading.result_content == ResultContent.DATABASE_IDS:
            return [selected_object.database_id for selected_object in selected_objects]
        result_loading = self.result_loading
        if self.eql_query._limit_ is not None:
            result_loading = replace(
                result_loading,
                selected_object_restriction=SelectedObjectRestriction.BOUND_IDS,
            )
        return result_loading.load_selected_objects(
            session=self.session,
            selection=selection,
            selected_objects=selected_objects,
        )

    def _select_ids_and_types(self) -> Select:
        """
        :return: The translated query, selecting the
            :attr:`~krrood.ormatic.stored_object.StoredObjectDAO.database_id` and
            :attr:`~krrood.ormatic.stored_object.StoredObjectDAO.polymorphic_type` of
            every object instead of the object.
        """
        selected_entity = self.sql_query.column_descriptions[0]["entity"]
        ordering_columns = (
            [] if self.ordering_column is None else [self.ordering_column]
        )
        return self.sql_query.with_only_columns(
            selected_entity.database_id.label(StoredObjectColumn.DATABASE_ID),
            selected_entity.polymorphic_type.label(StoredObjectColumn.POLYMORPHIC_TYPE),
            *ordering_columns,
            maintain_column_froms=True,
        )

    def _build_loader_options_of_selected_classes(self) -> tuple[Any, ...]:
        """
        :return: The loader options of :attr:`result_loading` for the objects the
            translated query selects as a whole.
        """
        return self.result_loading.build_loader_options(
            loaded_classes=[
                description["entity"]
                for description in self.sql_query.column_descriptions
                if description["entity"] is not None
                and description["expr"] is description["entity"]
            ]
        )

    def _object_daos(self, *, results: list[Any]) -> list[Any]:
        """
        :param results: The DAOs a query selected.
        :return: The results, with the rows in the table of every stored object that an
            open class's selection gives replaced by the DAOs of their objects.
        """
        stored_objects = [
            result for result in results if isinstance(result, StoredObjectDAO)
        ]
        if not stored_objects:
            return results
        object_daos = iter(
            StoredObjectDAO.object_daos(
                session=self.session,
                stored_objects=stored_objects,
                loader_options=self.result_loading.build_loader_options(
                    loaded_classes=()
                ),
                ids_per_statement=self.result_loading.ids_per_statement,
            )
        )
        return [
            next(object_daos) if isinstance(result, StoredObjectDAO) else result
            for result in results
        ]

    def _evaluate_set_of(self) -> list[Any]:
        """
        Evaluate a set_of() query.

        For Attribute variables: returns a list of dicts mapping each EQL variable
        to its corresponding column value.
        For Entity variables: returns a list of dicts mapping each EQL variable
        to its corresponding DAO object.

        :return: List of dicts mapping each variable to its value
        """
        selected = self.select_like._selected_variables_
        all_variables = all(
            isinstance(v, Variable) and not isinstance(v, Attribute) for v in selected
        )

        if not self.result_loading.loads_selected_rows:
            raise UnsupportedResultLoadingError(result_loading=self.result_loading)
        rows = self.session.execute(
            self.sql_query.options(*self._build_loader_options_of_selected_classes())
        ).all()

        if all_variables:
            # Entity variables — map each variable to its DAO object per row
            return [
                UnificationDict({var: dao for var, dao in zip(selected, row)})
                for row in rows
            ]

        # Attribute variables — map each variable to its column value per row
        return [
            UnificationDict({var: value for var, value in zip(selected, row)})
            for row in rows
        ]

    def __iter__(self):
        """
        Iterate over evaluation results.
        """
        yield from self.evaluate()

    def translate_query(self, *, query: SymbolicExpression) -> Any | None:
        """
        Translate an EQL query expression to SQL.

        :param query: The EQL query expression
        :return: SQLAlchemy expression or None
        """
        match query:
            case AND():
                return self.translate_and(query=query)
            case OR():
                return self.translate_or(query=query)
            case Not():
                inner = self.translate_query(query=query._child_)
                return sa_not(inner)
            case EQLExists():
                return self._translate_exists(exists_node=query)
            case Comparator():
                return self.translate_comparator(query=query)
            case Attribute():
                return self.translate_attribute(query=query)
            case Where():
                return self.translate_query(query=query.condition)
            case CaseWhen():
                return self.translate_case_when(query=query)
            case Variable():
                return None
            case _:
                raise UnsupportedQueryTypeError(query=query)

    def translate_case_when(self, *, query: CaseWhen) -> Any:
        """
        Translate EQL-node CaseWhen in a native SQLAlchemy case()-construct.
        """
        compiled_condition = self.translate_query(query=query.condition)

        compiled_then = self._translate_comparator_operand(operand=query.then_value)

        compiled_else = None
        if query.else_value is not None:
            compiled_else = self._translate_comparator_operand(operand=query.else_value)

        return case((compiled_condition, compiled_then), else_=compiled_else)

    def translate_and(self, *, query: AND) -> Any | None:
        """
        Translate an eql.AND query into an sql.AND.

        :param query: EQL query
        :return: SQL expression or None if all parts are handled via JOINs.
        """
        parts = self._collect_logical_parts(query=query)
        return self._combine_logical_parts(parts=parts, combiner=and_)

    def translate_or(self, *, query: OR) -> Any | None:
        """
        Translate an eql.OR query into an sql.OR.

        :param query: EQL query
        :return: SQL expression or None if all parts are handled via JOINs.
        """
        parts = self._collect_logical_parts(query=query)
        return self._combine_logical_parts(parts=parts, combiner=or_)

    def _collect_logical_parts(self, *, query: Any) -> list[Any]:
        """
        Collect parts from a binary logical expression.

        :param query: The logical expression (AND/OR)
        :return: List of translated parts
        """
        parts = []

        if hasattr(query, "left") and hasattr(query, "right"):
            left_part = self.translate_query(query=query.left)
            right_part = self.translate_query(query=query.right)
            if left_part is not None:
                parts.append(left_part)
            if right_part is not None:
                parts.append(right_part)
        else:
            children = query._children_ if hasattr(query, "_children_") else []
            for child in children:
                part = self.translate_query(query=child)
                if part is not None:
                    parts.append(part)

        return parts

    def _combine_logical_parts(self, *, parts: list[Any], combiner: Any) -> Any | None:
        """
        Combine logical parts using a combiner function.

        :param parts: List of parts to combine
        :param combiner: The combining function (and_ or or_)
        :return: Combined expression or None
        """
        if not parts:
            return None
        if len(parts) == 1:
            return parts[0]
        return combiner(*parts)

    def translate_comparator(self, *, query: Comparator) -> Any | None:
        """
        Translate an eql.Comparator query into a SQLAlchemy expression.

        :param query: The comparator query
        :return: SQLAlchemy expression or None if handled via JOIN
        """
        if self._is_attribute_equality_join(query=query):
            join_result = self._handle_attribute_equality_join(query=query)
            if join_result is not None:
                return None

        left = self._translate_comparator_operand(operand=query.left)
        right = self._translate_comparator_operand(operand=query.right)

        operation = query.operation
        operator_name = operation.__name__

        if operation is operator.contains or operator_name in (
            "contains",
            "not_contains",
            "in_",
        ):
            return self._handle_contains_operator(
                query=query, left=left, right=right, operator_name=operator_name
            )

        mapper = OperatorMapper()
        return mapper.map_comparison_operator(
            operation=operation, left=left, right=right
        )

    def _is_attribute_equality_join(self, *, query: Comparator) -> bool:
        """
        Check if a comparator represents an attribute equality join.

        :param query: The comparator query
        :return: True if it's an attribute equality join
        """
        operation_name = query.operation.__name__
        is_equality = query.operation is operator.eq or operation_name == "eq"
        both_attributes = isinstance(query.left, Attribute) and isinstance(
            query.right, Attribute
        )
        variable_and_attribute = (
            isinstance(query.left, Variable)
            and not isinstance(query.left, Literal)
            and isinstance(query.right, Attribute)
        ) or (
            isinstance(query.left, Attribute)
            and isinstance(query.right, Variable)
            and not isinstance(query.right, Literal)
        )

        return is_equality and (both_attributes or variable_and_attribute)

    def _handle_attribute_equality_join(self, *, query: Comparator) -> bool | None:
        """
        Handle an attribute equality join.

        :param query: The comparator query
        :return: True if JOIN was performed, None otherwise
        """
        resolver = AttributeChainResolver()
        rel_resolver = RelationshipResolver()

        # Normalize: ensure right side is always the Attribute
        if isinstance(query.left, Attribute) and isinstance(query.right, Variable):
            attribute_side = query.left
            variable_side = query.right
        elif isinstance(query.left, Variable) and isinstance(query.right, Attribute):
            attribute_side = query.right
            variable_side = query.left
        else:
            attribute_side = None
            variable_side = None

        if attribute_side is not None:
            attribute_dao = resolver.extract_base_dao(attribute=attribute_side)
            variable_dao = get_mapping_data_access_object_class(variable_side._type_)

            if attribute_dao is None or variable_dao is None:
                return None

            attribute_name = attribute_side._attribute_name_
            relationship, foreign_key = (
                rel_resolver.resolve_relationship_and_foreign_key(
                    dao_class=attribute_dao, attribute_name=attribute_name
                )
            )

            if relationship is None:
                return None

            variable_primary_key = variable_dao.database_id
            if variable_primary_key is None:
                return None

            if not self.join_manager.is_table_joined(dao_class=attribute_dao):
                onclause = foreign_key == variable_dao.database_id
                self.sql_query = self.sql_query.join(attribute_dao, onclause=onclause)
                self.join_manager.add_table_join(dao_class=attribute_dao)
                return True
            elif not self.join_manager.is_table_joined(dao_class=variable_dao):
                onclause = foreign_key == variable_dao.database_id
                self.sql_query = self.sql_query.join(variable_dao, onclause=onclause)
                self.join_manager.add_table_join(dao_class=variable_dao)
                return True
            else:
                # Table already joined — add as WHERE condition instead
                return None

        left_leaf = resolver.extract_leaf_variable(attribute=query.left)
        right_leaf = resolver.extract_leaf_variable(attribute=query.right)
        left_dao = resolver.extract_base_dao(attribute=query.left)
        right_dao = resolver.extract_base_dao(attribute=query.right)

        if left_leaf is right_leaf or left_dao is None or right_dao is None:
            return None

        left_attribute_name = query.left._attribute_name_
        right_attribute_name = query.right._attribute_name_

        left_rel, left_foreign_key = rel_resolver.resolve_relationship_and_foreign_key(
            dao_class=left_dao, attribute_name=left_attribute_name
        )
        right_rel, right_foreign_key = (
            rel_resolver.resolve_relationship_and_foreign_key(
                dao_class=right_dao, attribute_name=right_attribute_name
            )
        )

        if left_rel is None or right_rel is None:
            return None

        if isinstance(self.select_like, Entity):
            # The DAO class of the variable being selected (the "main" table in the query)
            selected_dao = self._require_dao_class(
                domain_type=self.select_like.selected_variable._type_
            )
            if left_dao is selected_dao:
                target_dao, target_foreign_key, source_foreign_key = (
                    right_dao,
                    right_foreign_key,
                    left_foreign_key,
                )
            else:
                target_dao, target_foreign_key, source_foreign_key = (
                    left_dao,
                    left_foreign_key,
                    right_foreign_key,
                )
        else:
            if not self.join_manager.is_table_joined(dao_class=left_dao):
                target_dao, target_foreign_key, source_foreign_key = (
                    left_dao,
                    left_foreign_key,
                    right_foreign_key,
                )
            elif not self.join_manager.is_table_joined(dao_class=right_dao):
                target_dao, target_foreign_key, source_foreign_key = (
                    right_dao,
                    right_foreign_key,
                    left_foreign_key,
                )
            else:
                return None

        if not self.join_manager.is_table_joined(dao_class=target_dao):
            onclause = target_foreign_key == source_foreign_key
            self.sql_query = self.sql_query.join(target_dao, onclause=onclause)
            self.join_manager.add_table_join(dao_class=target_dao)

        return True

    def _translate_comparator_operand(self, *, operand: Any) -> Any:
        """
        Translate a comparator operand to SQL.

        :param operand: The operand
        :return: Translated SQL value or expression
        """
        if isinstance(operand, Attribute):
            return self.translate_attribute(query=operand)

        if isinstance(operand, CountAll):
            return func.count()

        if isinstance(operand, Count):
            col = self.translate_query(query=operand._child_)
            return func.count() if col is None else func.count(col)

        if isinstance(operand, Max):
            col = self.translate_query(query=operand._child_)
            return func.max(col)

        if isinstance(operand, Min):
            col = self.translate_query(query=operand._child_)
            return func.min(col)

        if isinstance(operand, Average):
            col = self.translate_query(query=operand._child_)
            return func.avg(col)

        if isinstance(operand, Sum):
            col = self.translate_query(query=operand._child_)
            return func.sum(col)

        if isinstance(operand, CaseWhen):
            condition = self.translate_query(query=operand.condition)
            then_value = self._translate_comparator_operand(operand=operand.then_value)
            if operand.else_value is not None:
                else_value = self._translate_comparator_operand(
                    operand=operand.else_value
                )
                return case((condition, then_value), else_=else_value)
            return case((condition, then_value))

        if isinstance(operand, Literal):
            extractor = DomainValueExtractor(session=self.session)
            return extractor.extract_from_literal(literal_node=operand)

        if isinstance(operand, Variable):
            variable_dao = get_mapping_data_access_object_class(operand._type_)
            if variable_dao is not None:
                return variable_dao.database_id
            extractor = DomainValueExtractor(session=self.session)
            return extractor.extract_from_variable(variable=operand)

        return operand

    def _handle_contains_operator(
        self, *, query: Comparator, left: Any, right: Any, operator_name: str
    ) -> Any:
        """
        Handle contains/in operators with special cases.

        :param query: The comparator query
        :param left: Left operand (translated)
        :param right: Right operand (translated)
        :param operator_name: Name of the operator
        :return: SQLAlchemy expression
        """
        is_negated = operator_name == "not_contains"

        if (
            operator_name in ("contains", "in_")
            and isinstance(query.left, Literal)
            and isinstance(query.right, Attribute)
        ):
            extractor = DomainValueExtractor(session=self.session)
            values = extractor.extract_from_literal(literal_node=query.left)

            if not isinstance(values, list):
                values = [values]

            if len(values) == 1 and isinstance(values[0], (list, tuple)):
                values = values[0]

            if len(values) != 1 or (values and not isinstance(values[0], str)):
                column = self.translate_attribute(query=query.right)
                expression = column.in_(values)
                return sa_not(expression) if is_negated else expression

        mapper = OperatorMapper()
        return mapper.map_contains_operator(
            operation=query.operation, left=left, right=right
        )

    def translate_attribute(self, *, query: Attribute) -> Any:
        """
        Translate an eql.Attribute query into a SQLAlchemy column.

        :param query: The attribute query
        :return: SQLAlchemy column expression
        """
        attribute_names = self._collect_attribute_chain(query=query)
        base_class = self._extract_base_class(query=query)

        if base_class is None:
            raise AttributeChainRootHasNoTypeError(attribute=query)

        current_dao = self._require_dao_class(domain_type=base_class)

        return self._walk_attribute_chain(
            current_dao=current_dao, names=attribute_names
        )

    def _collect_attribute_chain(self, *, query: Attribute) -> list[str]:
        """
        Collect attribute names from the chain.

        :param query: The attribute query
        :return: List of attribute names (reversed, from base to leaf)
        """
        names = []
        node = query
        while isinstance(node, Attribute):
            names.append(node._attribute_name_)
            node = node._child_
        return list(reversed(names))

    def _extract_base_class(self, *, query: Attribute) -> type | None:
        """
        Extract the base class from an attribute chain.

        :param query: The attribute query
        :return: The base class or None
        """
        node = query
        while isinstance(node, Attribute):
            node = node._child_

        base_class = node._type_
        if base_class is None:
            if hasattr(node, "_var_"):
                var = node._var_
                if var is not None:
                    base_class = var._type_ if hasattr(var, "_type_") else None

        return base_class

    def _walk_attribute_chain(self, *, current_dao: type, names: list[str]) -> Any:
        """
        Walk the attribute chain and return the final column.

        :param current_dao: The starting DAO class
        :param names: List of attribute names to walk
        :return: SQLAlchemy column expression
        """
        rel_resolver = RelationshipResolver()

        for index, name in enumerate(names):
            current_dao = self._join_part_holding(
                dao_class=current_dao, attribute_name=name
            )
            mapper = sqlalchemy.inspection.inspect(current_dao)
            relationship = rel_resolver._find_relationship(
                mapper=mapper, attribute_name=name
            )

            if relationship is not None:
                if index == len(names) - 1:
                    local_column = next(iter(relationship.local_columns))
                    return getattr(current_dao, local_column.key)

                alias = self._apply_relationship_join(
                    dao_class=current_dao,
                    attribute_name=name,
                    relationship=relationship,
                )
                current_dao = self._join_declared_type(
                    joined_object=alias or relationship.entity.class_,
                    relationship=relationship,
                )
                continue

            if index != len(names) - 1:
                raise NonRelationshipInChainError(
                    dao_class=current_dao, attribute_name=name
                )

            if hasattr(current_dao, name):
                return getattr(current_dao, name)
            return self._join_subclass_columns(
                dao_class=current_dao, attribute_name=name
            )

        raise EmptyAttributeChainError(dao_class=current_dao, attribute_names=names)

    def _join_subclass_columns(
        self, *, dao_class: Any, attribute_name: str
    ) -> ColumnElement:
        """
        :param dao_class: A DAO class, or an alias of one, whose subclasses map a column
            it does not, such as a field typed with the type parameter of a generic.
        :param attribute_name: The attribute.
        :return: The value of the column for every object, from the table of whichever
            of the subclasses joined to the query declares it for the object.
        :raises MissingColumnError: If no subclass maps the column.
        """
        columns = {
            column.table: column
            for mapper in sqlalchemy.inspection.inspect(
                dao_class
            ).mapper.self_and_descendants
            if isinstance(mapper.attrs.get(attribute_name), ColumnProperty)
            for column in mapper.attrs[attribute_name].columns
        }
        if not columns:
            raise MissingColumnError(dao_class=dao_class, attribute_name=attribute_name)
        values = []
        for table, column in columns.items():
            table_alias = table.alias()
            self.sql_query = self.sql_query.outerjoin(
                table_alias, table_alias.c.database_id == dao_class.database_id
            )
            values.append(table_alias.corresponding_column(column))
        return func.coalesce(*values) if len(values) > 1 else values[0]

    def _join_part_holding(self, *, dao_class: Any, attribute_name: str) -> Any:
        """
        :param dao_class: A DAO class, or an alias of one, an attribute is read from.
        :param attribute_name: The attribute.
        :return: The alias of the part of *dao_class* holding the attribute, joined to
            the query, if a secondary base class of *dao_class* declares the attribute;
            *dao_class* itself otherwise.
        """
        mapper = sqlalchemy.inspection.inspect(dao_class).mapper
        if attribute_name in mapper.attrs:
            return dao_class
        for part_class in get_dao_schema(mapper.class_).part_classes:
            if attribute_name in sqlalchemy.inspection.inspect(part_class).attrs:
                return self._join_on_id(joined_object=dao_class, dao_class=part_class)
        return dao_class

    def _join_declared_type(self, *, joined_object: Any, relationship: Any) -> Any:
        """
        :param joined_object: The alias of the objects a relationship was joined to.
        :param relationship: The relationship.
        :return: The alias of the DAO of the type the relationship's field is declared
            with, joined to the query on the objects' ids, if the relationship refers to
            the table of every stored object; *joined_object* otherwise.
        """
        declared_type = relationship.info.get(RelationshipInformationKey.DECLARED_TYPE)
        if declared_type is None:
            return joined_object
        return self._join_on_id(
            joined_object=joined_object,
            dao_class=self._require_dao_class(domain_type=declared_type),
        )

    def _join_on_id(self, *, joined_object: Any, dao_class: type) -> Any:
        """
        :param joined_object: A DAO class, or an alias of one, in the query.
        :param dao_class: A DAO class holding other rows of the same objects.
        :return: The alias of *dao_class* joined to the query on the objects' ids, once
            per *joined_object*.
        """
        path = dao_class.__table__.name
        if self.join_manager.is_path_joined(
            dao_class=joined_object, attribute_name=path
        ):
            return self.join_manager.get_alias_for_path(
                dao_class=joined_object, attribute_name=path
            )
        alias = aliased(dao_class, flat=True)
        self.sql_query = self.sql_query.join(
            alias, alias.database_id == joined_object.database_id
        )
        self.join_manager.add_path_join(
            dao_class=joined_object, attribute_name=path, alias=alias
        )
        return alias

    def _apply_relationship_join(
        self, *, dao_class: type, attribute_name: str, relationship: Any
    ) -> Any:
        """
        Apply a JOIN for a relationship if not already joined.

        This uses an explicit SQLAlchemy alias for the relationship target and joins
        using the relationship attribute itself, allowing SQLAlchemy to derive the ON
        clause while still binding subsequent column references to the correct FROM
        element. This mirrors the default Core/ORM behavior for join(<entity>) that the
        tests compare against, but avoids implicit joins by returning the alias for
        downstream attribute resolution.

        :param dao_class: The DAO class where the relationship is defined
        :param attribute_name: The relationship attribute name on dao_class
        :param relationship: The SQLAlchemy relationship object
        """
        if self.join_manager.is_path_joined(
            dao_class=dao_class, attribute_name=attribute_name
        ):
            # Return the existing alias so downstream uses the same FROM element
            return self.join_manager.get_alias_for_path(
                dao_class=dao_class, attribute_name=attribute_name
            )

        # Resolve target DAO class and create a dedicated alias for this path
        target_dao = relationship.entity.class_
        from sqlalchemy.orm import aliased

        aliased_target = aliased(target_dao, flat=True)

        # Relationship attribute on the source class, e.g., PoseDAO.position
        relationship_attr = getattr(dao_class, attribute_name)

        # Perform the join using the relationship attribute so SQLAlchemy
        # determines the ON clause, while we control aliasing of the right side
        self.sql_query = self.sql_query.join(aliased_target, relationship_attr)

        # Record both the logical path and the table as joined to avoid duplicates
        self.join_manager.add_path_join(
            dao_class=dao_class, attribute_name=attribute_name, alias=aliased_target
        )
        # Track underlying table class as joined; alias class type differs but table is the same
        self.join_manager.add_table_join(dao_class=target_dao)

        return aliased_target

    def _translate_exists(self, *, exists_node: EQLExists) -> Any:
        """
        Translate an EQL
        :class:`~krrood.entity_query_language.operators.logical_quantifiers.Exists` node
        into a SQLAlchemy correlated EXISTS subquery.

        The existential variable's type must map to a DAO class. Conditions in the
        EXISTS body are translated without touching the outer query's JOINs so that
        outer-variable references become correlated column references.

        :param exists_node: The EQL Exists node (variable + condition).
        :return: A SQLAlchemy EXISTS expression.
        :raises NoDAOFoundForTypeError: When the existential variable type has no DAO.
        """
        existential_variable = exists_node.variable
        condition = exists_node.condition
        dao_class = self._require_dao_class(domain_type=existential_variable._type_)
        sub_where = self._translate_exists_condition(condition=condition)
        sub_query = select(literal(1)).select_from(dao_class)
        if sub_where is not None:
            sub_query = sub_query.where(sub_where)
        return sqlalchemy_exists(sub_query)

    def _translate_exists_condition(self, *, condition: Any) -> Any | None:
        """
        Translate a condition expression for use inside an EXISTS subquery.

        Unlike :meth:`translate_query`, this method does not mutate the outer query's
        JOIN state. Attribute-to-variable comparisons produce direct column comparisons
        (FK == PK) so that the outer variable acts as a correlated reference rather than
        triggering a JOIN.

        :param condition: The EQL condition expression.
        :return: SQLAlchemy predicate or None.
        """
        if isinstance(condition, Comparator):
            left = self._translate_comparator_operand(operand=condition.left)
            right = self._translate_comparator_operand(operand=condition.right)
            return OperatorMapper().map_comparison_operator(
                operation=condition.operation, left=left, right=right
            )
        if isinstance(condition, AND):
            children = self._extract_logical_children(node=condition)
            parts = [
                self._translate_exists_condition(condition=child) for child in children
            ]
            return self._combine_logical_parts(
                parts=[part for part in parts if part is not None], combiner=and_
            )
        if isinstance(condition, OR):
            children = self._extract_logical_children(node=condition)
            parts = [
                self._translate_exists_condition(condition=child) for child in children
            ]
            return self._combine_logical_parts(
                parts=[part for part in parts if part is not None], combiner=or_
            )
        if isinstance(condition, Not):
            inner = self._translate_exists_condition(condition=condition._child_)
            return sa_not(inner) if inner is not None else None
        return None

    def _extract_logical_children(self, *, node: Any) -> list[Any]:
        """
        Extract child conditions from an AND/OR node.

        :param node: AND or OR node.
        :return: List of child expressions.
        """
        if hasattr(node, "left") and hasattr(node, "right"):
            return [node.left, node.right]
        if hasattr(node, "_children_"):
            return list(node._children_)
        return []


def eql_to_sql(
    query: HasExpression,
    session: Session,
    *,
    result_loading: ResultLoading | None = None,
) -> EQLTranslator:
    """
    Translate an EQL query, or an object standing for one such as a match, to SQL.

    .. code-block:: python

        translator = eql_to_sql(query, session)

        # Joined into another query as common table expression:
        large_bodies = eql_to_sql(inner_query, session).sql_query.cte("large_bodies")
        outer_translator = eql_to_sql(outer_query, session)
        outer_translator.sql_query = (
            outer_translator.sql_query
            .join(large_bodies, large_bodies.c.database_id == ContainerDAO.database_id)
        )

    :param query: The EQL query, or the object standing for it
    :param session: The SQLAlchemy session
    :param result_loading: How the evaluation loads the selected objects; by default
        the one :meth:`ResultLoading.from_query` picks for *query*.
    :return: The translator holding the translated query
    :raises UnsupportedQueryTypeError: When *query* stands for an expression that is not
        a query.
    """
    expression = query._get_expression_()
    if not isinstance(expression, Query):
        raise UnsupportedQueryTypeError(query=expression)
    expression.build()
    result = EQLTranslator(
        eql_query=expression,
        session=session,
        result_loading=result_loading or ResultLoading.from_query(query=query),
    )
    result.translate()
    return result


# %% the query backend that answers through SQL


@dataclass(kw_only=True)
class SQLAlchemyBackend(SelectiveBackend):
    """
    A backend that selects elements from a database that is available via SQLAlchemy.
    """

    session_maker: sessionmaker
    """
    The session maker used for the database interactions.
    """

    def _evaluate(self, *, expression: Query) -> Iterable:
        session = self.session_maker()
        translator = eql_to_sql(
            expression,
            session,
            result_loading=ResultLoading.from_query(
                query=expression, relationship_loading=RelationshipLoading.AS_MAPPED
            ),
        )
        yield from translator.evaluate()
