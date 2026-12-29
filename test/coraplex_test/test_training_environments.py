"""
Tests of the training environments that generate and persist plan episodes.
"""

from __future__ import annotations

from sqlalchemy import select

from krrood.ormatic.data_access_objects.helper import to_data_access_object
from coraplex.training_environments.training_environment import (
    MoveToReachTrainingEnvironment,
)


def test_move_to_reach(coraplex_testing_session):
    """
    Every action the environment tried while generating episodes is stored as a reach.
    """
    from coraplex.orm.ormatic_interface import MoveToReachDAO

    training_environment = MoveToReachTrainingEnvironment(visualize=False)

    training_environment.generate_episodes(number_of_actions=2)

    assert len(training_environment.executed_plans) > 0

    coraplex_testing_session.add(
        to_data_access_object(source_object=training_environment)
    )
    coraplex_testing_session.commit()

    stored_reaches = coraplex_testing_session.scalars(select(MoveToReachDAO)).all()
    assert len(stored_reaches) == len(training_environment.tried_actions)
