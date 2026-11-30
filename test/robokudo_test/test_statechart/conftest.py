"""
Fixtures of the tests of RoboKudo's statechart nodes: a context holding the common
analysis structure and an executor ticking statecharts in it.
"""

from __future__ import annotations

# %% Imports

import pytest
from cramph.context import StatechartContext
from cramph.executor import StatechartExecutor
from semantic_digital_twin.world import World

from robokudo.statechart.common_analysis_structure_access import (
    CommonAnalysisStructureAccess,
)

# %% common analysis structure access and executor


@pytest.fixture()
def common_analysis_structure_access() -> CommonAnalysisStructureAccess:
    """
    :return: The extension holding the common analysis structure of
        :func:`statechart_executor`'s context.
    """
    return CommonAnalysisStructureAccess()


@pytest.fixture()
def statechart_executor(
    common_analysis_structure_access: CommonAnalysisStructureAccess,
) -> StatechartExecutor:
    """
    :return: An executor ticking statecharts in a context on an empty world that holds
        :func:`common_analysis_structure_access`.
    """
    context = StatechartContext.with_extensions(
        world=World(), extensions=[common_analysis_structure_access]
    )
    return StatechartExecutor(context=context)
