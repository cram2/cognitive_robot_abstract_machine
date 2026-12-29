"""
Tests of storing the symbol graph in a database.
"""

from __future__ import annotations

from sqlalchemy import select

from krrood.symbol_graph.symbol_graph import SymbolGraph
from krrood.ormatic.data_access_objects.helper import to_data_access_object
from ..dataset.example_classes import KRROODPosition


def test_symbol_graph_persistence(session, database):
    """
    Storing the symbol graph stores the symbols it holds, which come back unchanged.
    """
    from ..dataset.ormatic_interface import KRROODPositionDAO

    from ..dataset.ormatic_interface import KRROODPositionDAO

    p1 = KRROODPosition(x=1, y=2, z=3)

    symbol_graph = SymbolGraph()
    symbol_graph_dao = to_data_access_object(source_object=symbol_graph)

    session.add(symbol_graph_dao)
    session.commit()

    # # krrood_test the content of the database
    queried_p1 = session.scalars(select(KRROODPositionDAO)).one()

    assert p1.x == queried_p1.x
    assert p1.y == queried_p1.y
    assert p1.z == queried_p1.z

    p1_reconstructed = queried_p1.from_data_access_object()
    assert p1 == p1_reconstructed
