"""
Loads the ProcTHOR worlds from the database and saves which of their objects lie inside
which others.
"""

from __future__ import annotations

import itertools
import logging
import os

import prior
import tqdm
from sqlalchemy.orm import Session

import semantic_digital_twin.adapters.procthor.procthor_resolver
from krrood.symbol_graph.symbol_graph import SymbolGraph
from krrood.ormatic.data_access_objects.helper import to_data_access_object
from krrood.ormatic.data_access_objects.to_dao import ToDataAccessObjectState
from krrood.class_diagrams.utils import classes_of_module
from krrood.ormatic.utils import create_engine
from semantic_digital_twin.adapters.procthor.procthor_parser import ProcTHORParser
from semantic_digital_twin.adapters.procthor.procthor_resolver import (
    ProcthorResolver,
)
from semantic_digital_twin.reasoning.predicates import InsideOf
from semantic_digital_twin.world_description.world_entity import SemanticAnnotation


def parse_procthor_worlds_and_calculate_containment_ratio():
    """
    Parse every ProcTHOR house into a world and save the world, together with which of
    its objects lie inside which others, to the experiments database.
    """
    import semantic_digital_twin.orm.ormatic_interface  # noqa: F401

    semantic_world_database_uri = os.environ.get("SEMANTIC_DIGITAL_TWIN_DATABASE_URI")
    semantic_world_engine = create_engine(semantic_world_database_uri, echo=False)
    semantic_world_session = Session(semantic_world_engine)

    procthor_experiments_database_uri = os.environ.get(
        "PROCTHOR_EXPERIMENTS_DATABASE_URI"
    )
    procthor_experiments_engine = create_engine(
        procthor_experiments_database_uri, echo=False
    )
    # drop_database(procthor_experiments_engine)
    # Base.metadata.create_all(procthor_experiments_engine)
    procthor_experiments_session = Session(procthor_experiments_engine)

    dataset = prior.load_dataset("procthor-10k")

    # Iterate through all JSON files in the directory
    for index, house in enumerate(
        tqdm.tqdm(dataset["train"], desc="Parsing Procthor worlds")
    ):
        if index < 5058:
            continue
        try:
            parser = ProcTHORParser(
                name=f"house_{index}", house=house, session=semantic_world_session
            )
            world = parser.create_world()
        except Exception as e:
            logging.error(f"Error parsing house {index}: {e}")
            continue
        # resolve views
        resolver = ProcthorResolver(
            classes=[
                cls
                for cls in classes_of_module(
                    semantic_digital_twin.adapters.procthor.procthor_resolver
                )
                if issubclass(cls, SemanticAnnotation)
            ]
        )
        for body in world.bodies:
            resolved = resolver.resolve(name=body.name.name)
            if resolved:
                with world.modify_world():
                    world.add_semantic_annotation(
                        semantic_annotation=resolved(body=body), skip_duplicates=True
                    )

        state = ToDataAccessObjectState()
        daos = []

        world_dao = to_data_access_object(source_object=world, state=state)
        procthor_experiments_session.add(world_dao)

        for kse, other in itertools.product(
            world.kinematic_structure_entities, world.kinematic_structure_entities
        ):
            if kse != other:
                is_inside = InsideOf(body=kse, other=other)
                if is_inside.compute_containment_ratio() > 0.0:
                    dao = to_data_access_object(source_object=is_inside, state=state)
                    daos.append(dao)

        procthor_experiments_session.add_all(daos)
        procthor_experiments_session.commit()
        procthor_experiments_session.expunge_all()
        semantic_world_session.expunge_all()
        SymbolGraph().clear()


if __name__ == "__main__":
    parse_procthor_worlds_and_calculate_containment_ratio()
