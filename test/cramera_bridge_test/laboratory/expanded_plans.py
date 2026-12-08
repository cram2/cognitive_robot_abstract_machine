"""
The plans of the laboratory's demos, expanded without running.
"""

from typing_extensions import List, Tuple

from coraplex.plans.executors import KinematicallySimulatedPlanExecutor
from cramera_bridge.laboratory.handling import VesselTaskDemo
from cramera_bridge.performing import TaskContext
from cramph.composites import Sequence
from cramph.data_types import LifeCycleValue
from cramph.node import StatechartNode
from cramph.statechart import Statechart


def expanded_plan(demo: VesselTaskDemo) -> Tuple[TaskContext, Sequence]:
    """
    :param demo: A laboratory demo.
    :return: Its context and its plan at the authored start state, every action
        expanded in a statechart of its own and nothing run.
    """
    context = demo.build_context(demo.build_world())
    plan = demo.build_plan(context)
    executor = KinematicallySimulatedPlanExecutor(
        context=context.take_statechart_context()
    )
    statechart = Statechart(context=executor.context)
    statechart.add_node(node=plan)
    executor.prepare(statechart=statechart)
    return context, plan


def leaves(node: StatechartNode) -> List[StatechartNode]:
    """
    :param node: A plan node.
    :return: The node's leaves in execution order.
    """
    if not node.children:
        return [node]
    return [leaf for child in node.children for leaf in leaves(child)]


def set_life_cycle(node: StatechartNode, life_cycle: LifeCycleValue) -> None:
    """
    :param node: A node of an expanded plan.
    :param life_cycle: The state it is put in, as if it had run.
    """
    node.statechart.life_cycle_state[node] = life_cycle
