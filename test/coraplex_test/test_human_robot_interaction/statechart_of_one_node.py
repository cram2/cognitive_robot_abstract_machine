"""
Statecharts that hold a single node and end once it succeeded or failed, for testing
that node on its own.
"""

from __future__ import annotations

from cramph.context import ContextExtension, StatechartContext
from cramph.executor import StatechartExecutor
from cramph.node import EndStatechart, StatechartNode
from cramph.statechart import Statechart
from semantic_digital_twin.world import World

# %% compiling a statechart of one node


def compile_alone(
    *,
    node: StatechartNode,
    tick_duration: float = 0.1,
    extensions: list[ContextExtension] | None = None,
) -> StatechartExecutor:
    """
    :param tick_duration: How many seconds one tick stands for.
    :param extensions: The extensions of the context besides those every context has.
    :return: An executor of a statechart holding only `node`, ending once it succeeded
        or failed.
    """
    context = StatechartContext.with_extensions(
        world=World(), extensions=extensions or []
    )
    context.set_tick_duration(tick_duration=tick_duration)
    statechart = Statechart(context=context)
    statechart.add_node(node=node)
    statechart.add_node(node=EndStatechart.when_true(node=node))
    statechart.add_node(node=EndStatechart.when_failed(node=node))
    executor = StatechartExecutor(context=context)
    executor.compile(statechart=statechart)
    return executor


def run_until_end(*, node: StatechartNode, tick_duration: float = 0.1) -> None:
    """
    Run a statechart holding only `node` until it succeeded or failed.

    :param tick_duration: How many seconds one tick stands for.
    """
    compile_alone(node=node, tick_duration=tick_duration).tick_until_end()
