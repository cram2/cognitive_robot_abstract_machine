"""
The type hints of a class are resolved once, however many fields the class has.
"""

from __future__ import annotations

from dataclasses import is_dataclass

from krrood.class_diagrams.class_diagram import ClassDiagram, WrappedClass
from krrood.class_diagrams.utils import classes_of_module

from ..dataset import example_classes
from ..dataset.example_classes import KRROODPositionsSubclassWithAnotherKRROODPosition

# %% resolving the fields of a class


def test_every_class_of_the_diagram_is_looked_at_once_for_all_fields_of_a_class(
    monkeypatch,
):
    resolved_class = KRROODPositionsSubclassWithAnotherKRROODPosition
    diagram = ClassDiagram(
        classes=[
            clazz
            for clazz in classes_of_module(example_classes)
            if is_dataclass(clazz) and clazz is not resolved_class
        ]
    )
    diagram.add_node(clazz=resolved_class)
    wrapped_class = diagram.get_wrapped_class(clazz=resolved_class)

    classes_whose_name_was_read: list[WrappedClass] = []
    name_of_wrapped_class = WrappedClass.name

    def read_and_record_name(self: WrappedClass) -> str:
        classes_whose_name_was_read.append(self)
        return name_of_wrapped_class.fget(self)

    monkeypatch.setattr(WrappedClass, "name", property(read_and_record_name))

    for wrapped_field in wrapped_class.fields:
        wrapped_field.resolved_type

    assert len(wrapped_class.fields) > 1
    assert len(classes_whose_name_was_read) <= len(diagram.wrapped_classes)
