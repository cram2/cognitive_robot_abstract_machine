from krrood.class_diagrams.class_diagram import ClassDiagram

from ..dataset.orbiting_bodies import IsOrbitedBy, Moon, Planet

# %% relations a relation class infers


def test_a_class_diagram_adds_the_relations_a_relation_class_infers():
    diagram = ClassDiagram(classes=[Planet, Moon])

    assert [
        (relation.source.clazz, relation.target.clazz)
        for relation in diagram.relation_subgraph(relation_type=IsOrbitedBy).edges()
    ] == [(Planet, Moon)]


def test_a_relation_class_infers_nothing_the_diagram_does_not_imply():
    diagram = ClassDiagram(classes=[Planet])

    assert diagram.relation_subgraph(relation_type=IsOrbitedBy).edges() == []
