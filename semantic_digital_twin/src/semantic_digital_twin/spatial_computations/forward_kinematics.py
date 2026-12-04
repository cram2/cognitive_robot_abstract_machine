"""
Forward kinematics of a world: where each of its entities lies relative to another.
"""

from __future__ import absolute_import, annotations

from dataclasses import dataclass, field
from typing_extensions import TYPE_CHECKING
from uuid import UUID

import numpy as np
import rustworkx.visit

from krrood.patterns.caching import copy_memoize, memoize, clear_memoization_cache
from krrood.symbolic_math.symbolic_math import (
    CasadiLock,
    CompiledFunction,
    Matrix,
    VariableParameters,
)
from semantic_digital_twin.callbacks.callback import ModelChangeCallback
from semantic_digital_twin.datastructures.types import NpMatrix4x4
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from semantic_digital_twin.world_description.world_entity import (
    Connection,
    KinematicStructureEntity,
)

if TYPE_CHECKING:
    from semantic_digital_twin.world import ModelRevision


@dataclass(eq=False, kw_only=True)
class ForwardKinematicsManager(ModelChangeCallback):
    """
    Visitor class for collection various forward kinematics expressions in a world
    model.

    This class is designed to traverse a world, compute the forward kinematics transformations in batches for different
    use cases.
    1. Efficient computation of forward kinematics between any bodies in the world.
    2. Efficient computation of forward kinematics for all bodies with collisions for updating collision checkers.
    3. Efficient computation of forward kinematics as position and quaternion, useful for ROS tf.
    """

    compiled_all_fks: CompiledFunction = field(init=False, repr=False)

    forward_kinematics_for_all_bodies: np.ndarray = field(init=False, repr=False)
    """
    A 2D array containing the stacked forward kinematics expressions for all bodies in
    the world.

    Dimensions are ((number of bodies) * 4) x 4. They are computed in batch for
    efficiency.
    """

    body_id_to_forward_kinematics_idx: dict[UUID, int] = field(init=False, repr=False)
    """
    Given a body id, returns the index of the first row in
    `forward_kinematics_for_all_bodies` that corresponds to that body.
    """

    root_T_kse_expression_cache: dict[
        UUID, HomogeneousTransformationMatrix3Dimensional
    ] = field(init=False, repr=False)
    """
    The expression of each entity's transformation from the world's root, by the
    entity's identifier.
    """

    body_id_to_all_fk_index: dict[UUID, int] = field(init=False, repr=False)

    compiled_revision: ModelRevision | None = field(
        init=False, default=None, repr=False
    )
    """
    The kinematic structure the current expressions were compiled against.

    ``None`` until the first compilation. Lets :meth:`matches_world_structure` tell a
    stale set of expressions from an up-to-date one.
    """

    def on_model_change(self, **kwargs):
        if len(self._world.kinematic_structure_entities) == 0:
            return
        self.update_root_T_kse_expression_cache()
        clear_memoization_cache(self)
        self.compile()
        self.recompute()  # we need to recompute because other model updaters might need fk.
        self.compiled_revision = self._world.get_world_model_manager().revision

    @property
    def matches_world_structure(self) -> bool:
        """
        :return: Whether the compiled expressions still describe the world's kinematic
            structure, i.e. whether recompiling them would produce the same result.
        """
        return (
            self.compiled_revision is not None
            and self.compiled_revision == self._world.get_world_model_manager().revision
        )

    def update_root_T_kse_expression_cache(self):
        """
        Rebuilds :attr:`root_T_kse_expression_cache` by composing the connections from
        the root outward.
        """
        self.root_T_kse_expression_cache = {
            self._world.root.id: HomogeneousTransformationMatrix3Dimensional()
        }
        for parent, childs in rustworkx.bfs_successors(
            self._world.kinematic_structure, self._world.root.index
        ):
            root_T_parent = self.root_T_kse_expression_cache[parent.id]
            for child in childs:
                parent_C_child = self._world.get_connection(parent=parent, child=child)
                self.root_T_kse_expression_cache[child.id] = (
                    root_T_parent @ parent_C_child.origin_expression
                )

    def compile(self) -> None:
        """
        Compiles forward kinematics expressions for fast evaluation.
        """
        all_fks = Matrix.vstack(
            list_of_matrices=[
                self.root_T_kse_expression_cache[body.id]
                for body in self._world.kinematic_structure_entities
            ]
        )

        self.compiled_all_fks = all_fks.compile(
            parameters=VariableParameters.from_lists(
                self._world.state.position_float_variables
            )
        )
        self.compiled_all_fks.bind_args_to_memory_view(
            arg_idx=0, numpy_array=self._world.state.positions
        )
        self.body_id_to_all_fk_index = {
            body.id: i * 4
            for i, body in enumerate(self._world.kinematic_structure_entities)
        }

    def recompute(self) -> None:
        """
        Clears cache and recomputes all forward kinematics.

        Should be called after a state update.
        """
        clear_memoization_cache(self)
        self.forward_kinematics_for_all_bodies = self.compiled_all_fks.evaluate()

    @copy_memoize
    def compose_expression(
        self, *, root: KinematicStructureEntity, tip: KinematicStructureEntity
    ) -> HomogeneousTransformationMatrix3Dimensional:
        """
        :param root: The root KinematicStructureEntity in the kinematic chain.
            It determines the starting point of the forward kinematics calculation.
        :param tip: The tip KinematicStructureEntity in the kinematic chain.
            It determines the endpoint of the forward kinematics calculation.
        :return: An expression representing the computed forward kinematics of the tip KinematicStructureEntity relative to the root KinematicStructureEntity.
        """
        if root == self._world.root:
            return self.root_T_kse_expression_cache[tip.id]
        root_chain, tip_chain = self._world.compute_split_chain_of_connections(
            root=root, tip=tip
        )
        with CasadiLock():
            fk = HomogeneousTransformationMatrix3Dimensional()
            connection: Connection
            for connection in root_chain:
                tip_T_root = connection.origin_expression.inverse()
                fk = fk.dot(other=tip_T_root)
            for connection in tip_chain:
                fk = fk.dot(other=connection.origin_expression)
        fk.reference_frame = root
        fk.child_frame = tip
        return fk

    def compute(
        self, *, root: KinematicStructureEntity, tip: KinematicStructureEntity
    ) -> HomogeneousTransformationMatrix3Dimensional:
        """
        Compute the forward kinematics from the root KinematicStructureEntity to the tip
        KinematicStructureEntity.

        Calculate the transformation matrix representing the pose of the tip
        KinematicStructureEntity relative to the root KinematicStructureEntity.

        :param root: Root KinematicStructureEntity for which the kinematics are
            computed.
        :param tip: Tip KinematicStructureEntity to which the kinematics are computed.
        :return: Transformation matrix representing the relative pose of the tip
            KinematicStructureEntity with respect to the root KinematicStructureEntity.
        """
        return HomogeneousTransformationMatrix3Dimensional(
            data=self.compute_np(root=root, tip=tip),
            reference_frame=root,
            child_frame=tip,
        )

    @memoize
    def compute_np(
        self, *, root: KinematicStructureEntity, tip: KinematicStructureEntity
    ) -> NpMatrix4x4:
        """
        Computes the forward kinematics from the root body to the tip body, root_T_tip.

        This method computes the transformation matrix representing the pose of the tip
        body relative to the root body, expressed as a numpy ndarray.

        :param root: Root body for which the kinematics are computed.
        :param tip: Tip body to which the kinematics are computed.
        :return: Transformation matrix representing the relative pose of the tip body
            with respect to the root body.
        """
        root = root.id
        tip = tip.id
        root_is_world = root == self._world.root.id
        tip_is_world = tip == self._world.root.id

        if not tip_is_world:
            i = self.body_id_to_all_fk_index[tip]
            map_T_tip = self.forward_kinematics_for_all_bodies[i : i + 4]
            if root_is_world:
                return map_T_tip

        if not root_is_world:
            i = self.body_id_to_all_fk_index[root]
            map_T_root = self.forward_kinematics_for_all_bodies[i : i + 4]
            root_T_map = (
                HomogeneousTransformationMatrix3Dimensional.invert_numeric_matrix(
                    f1_T_f2=map_T_root
                )
            )
            if tip_is_world:
                return root_T_map

        if tip_is_world and root_is_world:
            return np.eye(4)

        return root_T_map @ map_T_tip
