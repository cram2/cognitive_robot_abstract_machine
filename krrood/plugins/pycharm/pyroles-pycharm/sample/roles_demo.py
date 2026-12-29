"""
Demo file for the Python Role Lens plugin.

Open this in the sandbox IDE launched by `./gradlew runIde` and try:
  - typing a dot after one of the objects below to see delegated members in completion
  - hovering a delegated attribute to see its inferred type
  - Ctrl/Cmd+Click on a delegated attribute to jump to its real declaration

The plugin reads the taker type from the ``Role[...]`` base's generic argument, and detects
the ``Role`` base structurally (it defines ``__getattr__``), so this works even though this
``Role`` is ``roles_demo.Role`` rather than the krrood ``Role`` configured in the plugin.
The taker is held in a domain-named field, exactly as krrood roles do.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing_extensions import Any, Generic, TypeVar

RoleTakerT = TypeVar("RoleTakerT")


@dataclass(kw_only=True)
class Role(Generic[RoleTakerT]):
    """
    A role that delegates the attributes it lacks to the taker it is held by.
    """

    associated_object: RoleTakerT
    """
    The taker this role is held by.
    """

    def __getattr__(self, name: str) -> Any:
        """
        :param name: An attribute the role does not declare.
        :return: The attribute of the taker.
        """
        return getattr(self.associated_object, name)


# --- An inheritance chain on the taker side -----------------------------------
@dataclass(kw_only=True)
class Entity:
    """
    An entity with an identifier.
    """

    id: int

    def describe(self) -> str:
        return f"<{type(self).__name__} {self.id}>"


@dataclass(kw_only=True)
class Person(Entity):
    """
    An entity with a name and an age.
    """

    name: str
    age: int


# --- A direct role ------------------------------------------------------------
@dataclass(kw_only=True)
class Teacher(Role[Person]):
    """
    A role a person takes on, with the courses taught.
    """

    courses: list[str] = field(default_factory=list)


# --- A transitive role (subclass of a role) -----------------------------------
@dataclass(kw_only=True)
class SeniorTeacher(Teacher):
    """
    A teacher with the years of tenure given.
    """

    tenure_years: int = 0


# --- A nested role (the taker is itself a role) -------------------------------
@dataclass(kw_only=True)
class Department(Role[Teacher]):
    """
    A role a teacher takes on, with a budget.
    """

    budget: float = 0.0


def demo() -> None:
    """
    Print members the plugin resolves through the role's taker.
    """
    teacher = Teacher(
        associated_object=Person(id=1, name="Ahmed", age=20), courses=["Math"]
    )
    print(teacher.name)  # from Person            -> str
    print(teacher.age)  # from Person            -> int
    print(teacher.id)  # inherited from Entity  -> int
    print(teacher.describe())  # inherited method
    print(teacher.courses)  # the role's own field

    senior = SeniorTeacher(
        associated_object=Person(id=2, name="Sara", age=35), tenure_years=8
    )
    print(senior.name)  # transitive: resolved through Teacher -> Role[Person]
    print(senior.tenure_years)

    dept = Department(associated_object=teacher, budget=1_000.0)
    print(dept.courses)  # nested: Department -> Role[Teacher] (Teacher's own field)
    print(dept.name)  # nested + delegated: Teacher -> Role[Person] -> Person


if __name__ == "__main__":
    demo()
