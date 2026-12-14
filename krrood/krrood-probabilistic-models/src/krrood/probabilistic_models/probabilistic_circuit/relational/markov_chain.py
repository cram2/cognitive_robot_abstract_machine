"""
A relational, EQL-grounded template for hidden Markov models expressed as probabilistic
circuits.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from typing_extensions import TYPE_CHECKING

from krrood.probabilistic_models.distributions.distributions import SymbolicDistribution
from krrood.probabilistic_models.distributions.multinomial import (
    MultinomialDistribution,
)
from krrood.probabilistic_models.exceptions import ShapeMismatchError
from krrood.probabilistic_models.probabilistic_circuit.relational.template import (
    RelationalDistributionTemplate,
)
from krrood.probabilistic_models.probabilistic_circuit.rx.probabilistic_circuit import (
    ProbabilisticCircuit,
    ProductUnit,
    SumUnit,
    Unit,
)

if TYPE_CHECKING:
    from krrood.entity_query_language.query.match import Match
    from krrood.probabilistic_models.probabilistic_circuit.relational.relational_probabilistic_circuit import (
        RelationalProbabilisticCircuit,
    )


@dataclass(kw_only=True)
class MarkovChainDistributionTemplate(RelationalDistributionTemplate):
    """
    A fitted distribution template for one sequential relation: one grounded circuit per
    position, chained into a hidden Markov model. The children of the root
    :class:`~krrood.probabilistic_models.probabilistic_circuit.rx.probabilistic_circuit.SumUnit` of each copy are the hidden states at that
    position, and ``root.subcircuits[s]`` is ``P(observation | state = s)``.
    """

    template_distribution: RelationalProbabilisticCircuit
    """
    The fitted :class:`RelationalProbabilisticCircuit` shared by every grounded part.
    """

    starting_distribution: SymbolicDistribution
    """
    Distribution over the chain's hidden state for the first grounded part. Its
    ``variable``'s domain enumerates the hidden states as ``0, 1, ..., K - 1``
    (``K`` = number of hidden states), the same indices ``root.subcircuits`` uses.
    """

    transition_model: MultinomialDistribution
    """
    Joint table over ``(state, next_state)`` pairs, row-stochastic given ``state``;
    applied between every consecutive pair of grounded parts.

    Both of its variables' domains must match :attr:`starting_distribution`'s.
    """

    def __post_init__(self):
        """
        :raises ShapeMismatchError: If the transition model is not over two variables with
            the domain of the starting distribution.
        """
        state_domain = self.starting_distribution.variable.domain
        transition_domains = tuple(
            variable.domain for variable in self.transition_model.variables
        )
        expected_domains = (state_domain, state_domain)
        if transition_domains != expected_domains:
            raise ShapeMismatchError(
                received_shape=transition_domains, expected_shape=expected_domains
            )

    @property
    def _state_count(self) -> int:
        return len(self.starting_distribution.variable.domain.simple_sets)

    def _starting_probability(self, *, state: int) -> float:
        """
        :param state: A state of the chain.
        :return: The probability that the chain starts in the state.
        """
        return self.starting_distribution.probabilities[hash(state)]

    def _transition_probability(self, *, state: int, next_state: int) -> float:
        """
        :param state: The state the chain is in.
        :param next_state: A state of the chain.
        :return: The probability of moving from the state to the next state.
        """
        return self.transition_model.probabilities[state, next_state]

    def ground(self, *, parts_to_ground: list[Match]) -> ProbabilisticCircuit:
        """
        Ground one copy of the template per part and chain them into a hidden Markov
        model.

        :param parts_to_ground: The query parts, one per position in the sequence, in
            sequence order.
        :return: A circuit over all variables implied by the query, with the per-
            position hidden states marginalized out. Empty if ``parts_to_ground`` is.
        """
        if len(parts_to_ground) == 0:
            return ProbabilisticCircuit()

        result = ProbabilisticCircuit()
        roots = [
            self._ground_and_mount_part(result=result, index=index, part=part)
            for index, part in enumerate(parts_to_ground)
        ]

        if len(roots[0].subcircuits) != self._state_count:
            raise ShapeMismatchError(
                received_shape=(len(roots[0].subcircuits),),
                expected_shape=(self._state_count,),
            )

        # Read every position's emission branches once, up front, since the chain
        # built below mutates the circuit -- if it re-read a position's branches
        # after mutating an earlier one, "state s" could stop meaning the same thing
        # at every position.
        emission_given_state = [list(root.subcircuits) for root in roots]

        self._point_root_at_hidden_markov_chain(
            result=result,
            first_root=roots[0],
            emission_given_state=emission_given_state,
        )

        result.remove_unreachable_nodes(root=roots[0])
        result.simplify()
        return result

    @staticmethod
    def _ground_and_rename_part(
        *,
        template_distribution: RelationalProbabilisticCircuit,
        part: Match,
        index: int,
        excluded_variables: list,
    ) -> ProbabilisticCircuit:
        """
        Ground one part and rename its variables under its namespace prefix.

        :param template_distribution: The fitted circuit grounded once per part.
        :param part: The query part being grounded.
        :param index: Position of the part in its parent list; used as fallback prefix
            when ``part`` does not carry a symbolic variable.
        :param excluded_variables: Variables left unrenamed, e.g. latent variables
            shared with a parent circuit.
        :return: A self-contained circuit ready to be mounted into a parent circuit.
        """
        part_circuit = template_distribution.ground(query=part)
        prefix = MarkovChainDistributionTemplate._prefix_for_part(
            part=part, index=index
        )
        part_circuit.rename_variables_with_prefix(
            prefix=prefix, excluded_variables=excluded_variables
        )
        return part_circuit

    @staticmethod
    def _mount_part(
        *, result: ProbabilisticCircuit, part_circuit: ProbabilisticCircuit
    ) -> Unit:
        """
        Mount an already-grounded, already-renamed part circuit into ``result``.

        :param result: The circuit ``part_circuit`` is mounted into.
        :param part_circuit: A self-contained circuit for one grounded part.
        :return: The root of the mounted part, owned by ``result``.
        """
        part_root_index = part_circuit.root.index
        node_index_map = result.mount(other=part_circuit.root)
        return node_index_map[part_root_index]

    def _ground_and_mount_part(
        self, *, result: ProbabilisticCircuit, index: int, part: Match
    ):
        """
        Ground one part of the sequence and mount it into ``result``.

        :param result: The circuit the grounded part is mounted into.
        :param index: Position of the part in the sequence; used as fallback prefix when
            ``part`` does not carry a symbolic variable.
        :param part: The query part being grounded.
        :return: The root of the mounted part, owned by ``result``.
        """
        part_circuit = self._ground_and_rename_part(
            template_distribution=self.template_distribution,
            part=part,
            index=index,
            excluded_variables=[],
        )
        return self._mount_part(result=result, part_circuit=part_circuit)

    def _point_root_at_hidden_markov_chain(
        self,
        *,
        result: ProbabilisticCircuit,
        first_root: SumUnit,
        emission_given_state: list,
    ) -> None:
        """
        Rebuild ``first_root``'s edges so it becomes the root of the whole chain, from the last
        position back to the first: each position pairs its emission with the sum of the next
        position's continuations, weighted by :attr:`transition_model`, and ``first_root``
        weights the whole continuations by :attr:`starting_distribution`.

        :param result: The circuit every new node is added to.
        :param first_root: The mounted root of the first grounded part; ends up as
            the root of the whole chain.
        :param emission_given_state: ``emission_given_state[t][s]`` is
            ``P(observation_t | state_t = s)``, read once before any mutation.
        """
        continuation_given_state = emission_given_state[-1]
        for position in reversed(range(len(emission_given_state) - 1)):
            continuation_given_state = self._continuation_given_state_at(
                result=result,
                position=position,
                next_continuation_given_state=continuation_given_state,
                emission_given_state=emission_given_state,
            )

        for state, own_subcircuit in enumerate(emission_given_state[0]):
            result.remove_edge(parent=first_root, child=own_subcircuit)
            first_root.add_subcircuit(
                subcircuit=continuation_given_state[state],
                log_weight=np.log(self._starting_probability(state=state)),
            )

    def _continuation_given_state_at(
        self,
        *,
        result: ProbabilisticCircuit,
        position: int,
        next_continuation_given_state: list,
        emission_given_state: list,
    ) -> list:
        """
        Build ``P(observation_position, ..., observation_{T-1} | state_position = s)``
        for every state ``s``, from the next position's already-built continuations.

        :param result: The circuit every new node is added to.
        :param position: The position this continuation is built for.
        :param next_continuation_given_state: Position ``position + 1``'s already-built
            continuations, indexed by state.
        :param emission_given_state: ``emission_given_state[t][s]`` is
            ``P(observation_t | state_t = s)``.
        :return: The new continuations for ``position``, indexed by state.
        """
        return [
            self._joint_of_emission_and_transition(
                result=result,
                position=position,
                state=state,
                next_continuation_given_state=next_continuation_given_state,
                emission_given_state=emission_given_state,
            )
            for state in range(self._state_count)
        ]

    def _joint_of_emission_and_transition(
        self,
        *,
        result: ProbabilisticCircuit,
        position: int,
        state: int,
        next_continuation_given_state: list,
        emission_given_state: list,
    ) -> ProductUnit:
        """
        Build ``P(observation_position, ..., observation_{T-1} | state_position = state)``:
        the current position's own emission, paired with a sum over the next state of
        its continuation weighted by the transition probability.

        :param result: The circuit every new node is added to.
        :param position: The position this joint is built for.
        :param state: The state of ``position`` this joint is conditioned on.
        :param next_continuation_given_state: Position ``position + 1``'s already-built
            continuations, indexed by state.
        :param emission_given_state: ``emission_given_state[t][s]`` is
            ``P(observation_t | state_t = s)``.
        :return: The joint's root.
        """
        transition = SumUnit(probabilistic_circuit=result)
        for next_state in range(self._state_count):
            transition.add_subcircuit(
                subcircuit=next_continuation_given_state[next_state],
                log_weight=np.log(
                    self._transition_probability(state=state, next_state=next_state)
                ),
            )
        joint = ProductUnit(probabilistic_circuit=result)
        joint.add_subcircuit(subcircuit=emission_given_state[position][state])
        joint.add_subcircuit(subcircuit=transition)
        return joint
