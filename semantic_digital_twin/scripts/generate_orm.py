"""
Generate the ORM interface of semantic_digital_twin, built on the one of
:mod:`krrood.probabilistic_models`, together with the colours of
:mod:`krrood_image.color` and the images of :mod:`krrood_image.image`.

Classes that :mod:`semantic_digital_twin.orm.model` maps itself are mapped there.
"""

from __future__ import annotations

import logging
from pathlib import Path

import trimesh

import krrood.probabilistic_models.orm.ormatic_interface
import krrood_image.color
import krrood_image.image
import semantic_digital_twin
import semantic_digital_twin.orm.model

import semantic_digital_twin.adapters.procthor.procthor_resolver
from semantic_digital_twin.collision_checking.pybullet_collision_detector import (
    CheckedGeometry,
    PlacedGeometry,
)
from semantic_digital_twin.adapters.usd.parser import (
    USDComponent,
    USDJointedLinks,
    USDSceneContent,
)
from krrood.entity_query_language.predicate import SymbolicCallable
from krrood.ormatic.ormatic import ORMatic
from krrood.utils import recursive_subclasses
import semantic_digital_twin.reasoning.predicates
import semantic_digital_twin.reasoning.world_rdr.rules
from semantic_digital_twin.semantic_annotations.position_descriptions import (
    SemanticDirection,
)
from semantic_digital_twin.spatial_computations.forward_kinematics import (
    ForwardKinematicsManager,
)
from semantic_digital_twin.collision_checking.collision_sphere_fitting import (
    BodySphereFitter,
    BodySphereHistory,
    SphereEditor,
    SphereFit,
    SphereFitAccuracy,
    SphereFitOptions,
)
from semantic_digital_twin.testing import StateChangeCounter
from semantic_digital_twin.spatial_computations.raytracer import (
    RayTracer,
    TracedShape,
)
from semantic_digital_twin.spatial_computations.sphere_approximation import (
    SphereApproximationLossTerm,
    MeshSamples,
    NearestSphereDistances,
    OutwardMeshParts,
    SphereApproximation,
    SphereApproximationFocus,
    SphereApproximationLoss,
    SphereApproximationLossWeights,
    SphereApproximationQuality,
    SphereSet,
    ResidualPenalty,
)
from semantic_digital_twin.world import (
    ResetStateContextManager,
    WorldEntityRebinding,
    WorldModelUpdateContextManager,
    WorldStateBatchContextManager,
)
from semantic_digital_twin.world_description.mesh_file_storage import MeshFileStorage

# remove classes that should not be mapped
ignore_classes = {
    ResetStateContextManager,
    WorldModelUpdateContextManager,
    WorldStateBatchContextManager,
    WorldEntityRebinding,
    StateChangeCounter,
    ForwardKinematicsManager,
    RayTracer,
    TracedShape,
    CheckedGeometry,
    PlacedGeometry,
    MeshFileStorage,
    SphereApproximationLossTerm,
    MeshSamples,
    NearestSphereDistances,
    OutwardMeshParts,
    SphereApproximation,
    SphereApproximationFocus,
    SphereApproximationLoss,
    SphereApproximationLossWeights,
    SphereApproximationQuality,
    SphereSet,
    ResidualPenalty,
    BodySphereFitter,
    BodySphereHistory,
    SphereEditor,
    SphereFit,
    SphereFitAccuracy,
    SphereFitOptions,
    semantic_digital_twin.adapters.procthor.procthor_resolver.ProcthorResolver,
    SemanticDirection,
    # What a USD parser builds while it reads a stage, not something a world stores.
    USDComponent,
    USDJointedLinks,
    USDSceneContent,
    # A symbolic operation is a step of a query, not something a world stores, so none of
    # them is mapped. The modules defining them are imported above so that they are all
    # declared by the time this is read.
    *recursive_subclasses(SymbolicCallable),
}


# %% Interface generation
def generate_orm():
    """
    Generate the ORM classes for the coraplex package.
    """
    logging.basicConfig(level=logging.INFO)  # Or your preferred config
    logging.getLogger("krrood").setLevel(logging.DEBUG)

    ormatic = ORMatic.from_package(
        packages=[semantic_digital_twin, krrood_image.color, krrood_image.image],
        ormatic_interface_dependencies=[
            krrood.probabilistic_models.orm.ormatic_interface
        ],
        ignored_classes=ignore_classes,
        type_mappings={
            trimesh.Trimesh: semantic_digital_twin.orm.model.TrimeshType,
        },
    )
    ormatic.make_all_tables()
    ormatic_interface_path = (
        Path(__file__).parent.parent
        / "src"
        / "semantic_digital_twin"
        / "orm"
        / "ormatic_interface.py"
    )

    with open(ormatic_interface_path, "w") as f:
        ormatic.to_sqlalchemy_file(file=f)


if __name__ == "__main__":
    generate_orm()
