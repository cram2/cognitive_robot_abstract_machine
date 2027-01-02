"""
Values of the fields of one class.
"""

from __future__ import annotations

from typing_extensions import TypeAlias, TypeVar

ValueType = TypeVar("ValueType")
"""
What is kept for every field.
"""

ValuesByField: TypeAlias = dict[str, ValueType]
"""
Values of one type for fields of a class, keyed by the name of the field.
"""
