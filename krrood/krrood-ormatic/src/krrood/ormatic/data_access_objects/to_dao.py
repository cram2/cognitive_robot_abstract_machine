"""
The state and the work items of converting objects to data access objects.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from functools import lru_cache
from typing_extensions import get_origin, Any, TYPE_CHECKING

from krrood.ormatic.data_access_objects.helper import to_data_access_object
from krrood.ormatic.data_access_objects.base import (
    DataAccessObjectWorkItem,
    DataAccessObjectState,
)

from krrood.ormatic.data_access_objects.alternative_mappings import AlternativeMapping
from krrood.ormatic.data_access_objects.base import InstanceDict
from krrood.patterns.dataclass_association_with_delegation import DerivedAssociation

if TYPE_CHECKING:
    from krrood.ormatic.data_access_objects.dao import (
        DataAccessObject,
    )


@lru_cache(maxsize=None)
def _get_alternative_mapping_class(
    dao_clazz: type[DataAccessObject],
) -> type[AlternativeMapping] | None:
    """
    :param dao_clazz: The DAO class to check.
    :return: The AlternativeMapping class of the DAO's original class, or None.
    """
    original_class = dao_clazz.original_class()
    # Handle GenericAlias which cannot be used with issubclass in some python versions
    # or might not be what we want to check for AlternativeMapping anyway.
    origin = get_origin(original_class) or original_class
    if inspect.isclass(origin) and issubclass(origin, AlternativeMapping):
        return origin
    return None


@dataclass(kw_only=True)
class ToDataAccessObjectWorkItem(DataAccessObjectWorkItem):
    """
    Work item for converting an object to a Data Access Object.
    """

    source_object: Any
    alternative_base: type[DataAccessObject] | None = None


@dataclass(kw_only=True)
class ToDataAccessObjectState(DataAccessObjectState[ToDataAccessObjectWorkItem]):
    """
    State for converting objects to Data Access Objects.
    """

    keep_alive: InstanceDict = field(default_factory=dict)
    """
    Dictionary that prevents objects from being garbage collected.
    """

    stored_alongside: tuple[type[DerivedAssociation], ...] = ()
    """
    The families of derived associations stored alongside every converted object that
    has a class of them.
    """

    def push_work_item(
        self,
        *,
        source_object: Any,
        dao_instance: DataAccessObject,
        alternative_base: type[DataAccessObject] | None = None,
    ):
        """
        Add a new work item to the processing queue.

        :param source_object: The object being converted.
        :param dao_instance: The DAO instance being populated.
        :param alternative_base: Base class for alternative mapping, if any.
        """
        self.work_items.append(
            ToDataAccessObjectWorkItem(
                dao_instance=dao_instance,
                source_object=source_object,
                alternative_base=alternative_base,
            )
        )

    def apply_alternative_mapping_if_needed(
        self, *, dao_clazz: type[DataAccessObject], source_object: Any
    ) -> Any:
        """
        Apply an alternative mapping if the DAO class requires it.

        :param dao_clazz: The DAO class to check.
        :param source_object: The object being converted.
        :return: The source object or the result of alternative mapping.
        """
        alternative_mapping_class = _get_alternative_mapping_class(dao_clazz)
        if alternative_mapping_class is not None:
            return alternative_mapping_class.to_data_access_object(
                source_object=source_object, state=self
            )
        return source_object

    def register(self, *, source: Any, target: DataAccessObject) -> None:
        """
        Register a partially built DAO in the memoization stores.

        :param source_object: The object being converted.
        :param dao_instance: The partially built DAO.
        """
        super().register(source=source, target=target)
        self.keep_alive[id(source)] = source

    def register_allocated(
        self, *, source: Any, mapped_source: Any, target: DataAccessObject
    ) -> None:
        """
        Register a newly allocated DAO for an object and for what an alternative mapping
        made of the object, and store the derived associations of the object.

        :param source: The object being converted.
        :param mapped_source: The mapped object, or the object itself without a mapping.
        :param target: The DAO.
        """
        self.register(source=source, target=target)
        if mapped_source is not source:
            self.register(source=mapped_source, target=target)
        target._store_derived_associations(source_object=source, state=self)
