"""
The record ``sample.json`` the fruit-cutting generator writes beside each sample's model,
mirrored in dataclasses.
"""

from __future__ import annotations

# %% Imports

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import StrEnum

from krrood.random_events.interval import Bound, SimpleInterval
from typing_extensions import TYPE_CHECKING, Any, Generic, Self, TypeVar

from krrood.patterns.classproperty import classproperty
from krrood.patterns.subclass_safe_generic import SubClassSafeGeneric
from krrood.utils import recursive_subclasses
from semantic_digital_twin.adapters.fruit_cutting_research.exceptions import (
    StageUnknownToFruit,
    UnknownFruitCuttingFruit,
    UnknownTissueId,
)
from semantic_digital_twin.semantic_annotations.qualities.quality import (
    MassDensity,
    MaterialElasticity,
    Ripeness,
    RipenessStage,
)
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Apple,
    Avocado,
    Banana,
    CitrusSegment,
    Core,
    Cucumber,
    Flesh,
    Fruit,
    FruitPart,
    Orange,
    Peach,
    Peel,
    Pit,
    Pith,
    Seed,
    SeedChamber,
    Stem,
    Strawberry,
    Watermelon,
)

if TYPE_CHECKING:
    from semantic_digital_twin.world_description.world_entity import Body

# %% Files and keys


class FruitCuttingSampleFile(StrEnum):
    """
    The files of one sample in its folder.
    """

    RECORD = "sample.json"
    """
    The record of what the generator drew for the sample.
    """

    MODEL = "fruit.usdz"
    """
    The sample's USD model, one mesh per tissue and one prim per rigid body.
    """


class FruitCuttingRecordKey(StrEnum):
    """
    The keys of a sample's record that the parser reads.
    """

    FRUIT = "fruit"
    """
    The generator's name of the fruit the sample is, a
    :attr:`FruitCuttingFruit.generator_name`.
    """

    SEED = "seed"
    """
    The seed of the random stream the sample was drawn from.
    """

    INDEX = "index"
    """
    The index of the sample among those drawn with its seed.
    """

    STAGE = "stage"
    """
    The ripening stage the sample was drawn at, a :class:`FruitCuttingStage`.
    """

    MATERIAL_ORDER = "material_order"
    """
    The names of the sample's tissues, in the order the tissue ids of its meshes count
    them from 1.
    """

    MATERIALS = "materials"
    """
    The material values of each tissue, by tissue name.
    """

    RIGID_BODIES = "rigid_bodies"
    """
    The parts simulated as rigid bodies, such as seeds and pits.
    """

    DENSITY = "density_kg_m3"
    """
    In a tissue's material values: its mass density in kilograms per cubic metre.
    """

    YOUNGS_MODULUS = "E_MPa"
    """
    In a tissue's material values: its Young's modulus in megapascals.
    """

    POISSONS_RATIO = "nu"
    """
    In a tissue's material values: its Poisson's ratio.
    """

    MATERIAL = "material"
    """
    In a rigid body's entry: the name of the tissue it is made of.
    """

    PATH = "path"
    """
    In a rigid body's entry: the path of its prim in the sample's model.
    """


# %% Stages and tissues


class FruitCuttingStage(StrEnum):
    """
    The ripening stages the templates name, each with its own material ranges. Which
    fruit has which stage, and how ripe each leaves it, is up to that fruit's
    :class:`FruitCuttingFruit`.
    """

    REFERENCE = "reference"
    """
    The single appearance of a fruit whose template infers no ripening.
    """

    GREEN = "green"
    """
    A green banana.
    """

    YELLOW = "yellow"
    """
    A yellow banana.
    """

    FIRM = "firm"
    """
    A firm avocado.
    """

    RIPE = "ripe"
    """
    A ripe avocado.
    """


class FruitCuttingTissue(StrEnum):
    """
    The tissues the templates give materials, by the names their records use.
    """

    PEEL = "Peel"
    """
    The skin of an apple, avocado, banana, cucumber, peach or strawberry.
    """

    RIND = "Rind"
    """
    The peel of an orange or a watermelon.
    """

    GREEN_RIND = "GreenRind"
    """
    The outer layer of a watermelon's rind, which shares the rind's mesh.
    """

    PULP = "Pulp"
    """
    The flesh of every fruit, divided into segments in an orange.
    """

    MEMBRANE = "Membrane"
    """
    The membrane around each segment of an orange, which shares the segment's mesh.
    """

    CORE = "Core"
    """
    The soft core of an apple.
    """

    SEEDS = "Seeds"
    """
    The movable seeds of an apple, each a rigid body; the apple's template names them in
    the plural.
    """

    SEED = "Seed"
    """
    The movable seeds of a watermelon, each a rigid body; the melon's template names them
    in the singular.
    """

    STEM = "Stem"
    """
    The stalk of an apple or a peach.
    """

    PIT = "Pit"
    """
    The fixed pit of an avocado, a rigid body outside the fruit's prim.
    """

    STONE = "Stone"
    """
    The fixed stone of a peach, a rigid body.
    """

    SEED_CHAMBER = "SeedChamber"
    """
    The soft, continuous seed chamber of a cucumber.
    """

    PITH = "Pith"
    """
    The central pith of a strawberry.
    """


# %% Fruits

GenericFruit = TypeVar("GenericFruit", bound=Fruit)


@dataclass(kw_only=True)
class FruitCuttingFruit(Generic[GenericFruit], SubClassSafeGeneric, ABC):
    """
    A fruit the generator has a template for, at the stage a sample was drawn at. Each
    subclass binds the semantic annotation the fruit becomes.
    """

    stage: FruitCuttingStage
    """
    The ripening stage the sample was drawn at.
    """

    def __post_init__(self) -> None:
        """
        :raises StageUnknownToFruit: If the fruit's template has no :attr:`stage`.
        """
        if self.stage not in self.ripeness_stages:
            raise StageUnknownToFruit(fruit=self)

    @classproperty
    @abstractmethod
    def generator_name(cls) -> str:
        """
        :return: The name the generator's templates and records give the fruit.
        """

    @classproperty
    @abstractmethod
    def ripeness_stages(cls) -> dict[FruitCuttingStage, RipenessStage | None]:
        """
        :return: The stages the fruit's template has, each with the ripeness stage a
            fruit drawn at it has, ``None`` for a stage that says nothing about ripening.

        .. note:: The templates name stages by colour or firmness and never say how ripe
            each is; the ripeness stages are our reading of those names.
        """

    @classproperty
    @abstractmethod
    def part_types(cls) -> dict[FruitCuttingTissue, type[FruitPart]]:
        """
        :return: The tissues of the fruit's template that make up a part, each with the
            type of that part. A tissue not listed is no part of its own.
        """

    @classproperty
    def fruit_type(cls) -> type[GenericFruit]:
        """
        :return: The type of semantic annotation the fruit becomes.
        """
        return cls.get_type_of_generic_parameter(parameter=GenericFruit)

    @classmethod
    def from_json(cls, *, data: dict[str, Any]) -> FruitCuttingFruit:
        """
        :param data: A sample's record as JSON data.
        :return: The fruit the record names, at the record's stage.
        :raises UnknownFruitCuttingFruit: If no fruit has the record's generator name.
        :raises StageUnknownToFruit: If the fruit has no stage of that name.
        """
        generator_name = data[FruitCuttingRecordKey.FRUIT]
        fruit_classes = [
            fruit_class
            for fruit_class in recursive_subclasses(FruitCuttingFruit)
            if fruit_class.generator_name == generator_name
        ]
        if len(fruit_classes) != 1:
            raise UnknownFruitCuttingFruit(generator_name=generator_name)
        [fruit_class] = fruit_classes
        return fruit_class(stage=FruitCuttingStage(data[FruitCuttingRecordKey.STAGE]))

    @property
    def ripeness(self) -> Ripeness | None:
        """
        :return: The ripeness of the fruit at :attr:`stage`, ``None`` if the stage says
            nothing about ripening.
        """
        ripeness_stage = self.ripeness_stages[self.stage]
        if ripeness_stage is None:
            return None
        return Ripeness.from_stage(stage=ripeness_stage)

    def to_semantic_annotation(self, *, root: Body) -> GenericFruit:
        """
        :param root: The body of the fruit.
        :return: The fruit as a semantic annotation, with its ripeness.
        """
        return self.fruit_type(root=root, ripeness=self.ripeness)


@dataclass(kw_only=True)
class FruitCuttingApple(FruitCuttingFruit[Apple]):
    """
    An apple: peel, flesh, a soft core, movable seeds and a stem.
    """

    @classproperty
    def generator_name(cls) -> str:
        return "apple"

    @classproperty
    def ripeness_stages(cls) -> dict[FruitCuttingStage, RipenessStage | None]:
        return {FruitCuttingStage.REFERENCE: None}

    @classproperty
    def part_types(cls) -> dict[FruitCuttingTissue, type[FruitPart]]:
        return {
            FruitCuttingTissue.PEEL: Peel,
            FruitCuttingTissue.PULP: Flesh,
            FruitCuttingTissue.CORE: Core,
            FruitCuttingTissue.SEEDS: Seed,
            FruitCuttingTissue.STEM: Stem,
        }


@dataclass(kw_only=True)
class FruitCuttingAvocado(FruitCuttingFruit[Avocado]):
    """
    An avocado: peel, flesh and a fixed pit. We read its ``firm`` stage as unripe and
    its ``ripe`` stage as ripe; the template calls both only the endpoints of a Hass
    avocado's flesh.
    """

    @classproperty
    def generator_name(cls) -> str:
        return "avocado"

    @classproperty
    def ripeness_stages(cls) -> dict[FruitCuttingStage, RipenessStage | None]:
        return {
            FruitCuttingStage.FIRM: RipenessStage.UNRIPE,
            FruitCuttingStage.RIPE: RipenessStage.RIPE,
        }

    @classproperty
    def part_types(cls) -> dict[FruitCuttingTissue, type[FruitPart]]:
        return {
            FruitCuttingTissue.PEEL: Peel,
            FruitCuttingTissue.PULP: Flesh,
            FruitCuttingTissue.PIT: Pit,
        }


@dataclass(kw_only=True)
class FruitCuttingBanana(FruitCuttingFruit[Banana]):
    """
    A banana: peel, its stalk included, and flesh. The template names its stages by the
    peel's colour; we read ``green`` as unripe and ``yellow`` as ripe.
    """

    @classproperty
    def generator_name(cls) -> str:
        return "banana"

    @classproperty
    def ripeness_stages(cls) -> dict[FruitCuttingStage, RipenessStage | None]:
        return {
            FruitCuttingStage.GREEN: RipenessStage.UNRIPE,
            FruitCuttingStage.YELLOW: RipenessStage.RIPE,
        }

    @classproperty
    def part_types(cls) -> dict[FruitCuttingTissue, type[FruitPart]]:
        return {FruitCuttingTissue.PEEL: Peel, FruitCuttingTissue.PULP: Flesh}


@dataclass(kw_only=True)
class FruitCuttingCucumber(FruitCuttingFruit[Cucumber]):
    """
    A cucumber: peel, flesh and a soft seed chamber.
    """

    @classproperty
    def generator_name(cls) -> str:
        return "cucumber"

    @classproperty
    def ripeness_stages(cls) -> dict[FruitCuttingStage, RipenessStage | None]:
        return {FruitCuttingStage.REFERENCE: None}

    @classproperty
    def part_types(cls) -> dict[FruitCuttingTissue, type[FruitPart]]:
        return {
            FruitCuttingTissue.PEEL: Peel,
            FruitCuttingTissue.PULP: Flesh,
            FruitCuttingTissue.SEED_CHAMBER: SeedChamber,
        }


@dataclass(kw_only=True)
class FruitCuttingMelon(FruitCuttingFruit[Watermelon]):
    """
    A watermelon: a rind of two layers, whose outer green layer is no part of its own,
    flesh and movable seeds.
    """

    @classproperty
    def generator_name(cls) -> str:
        return "melon"

    @classproperty
    def ripeness_stages(cls) -> dict[FruitCuttingStage, RipenessStage | None]:
        return {FruitCuttingStage.REFERENCE: None}

    @classproperty
    def part_types(cls) -> dict[FruitCuttingTissue, type[FruitPart]]:
        return {
            FruitCuttingTissue.RIND: Peel,
            FruitCuttingTissue.PULP: Flesh,
            FruitCuttingTissue.SEED: Seed,
        }


@dataclass(kw_only=True)
class FruitCuttingOrange(FruitCuttingFruit[Orange]):
    """
    An orange: peel and pulp in segments, each wrapped in a membrane that is no part of
    its own.
    """

    @classproperty
    def generator_name(cls) -> str:
        return "orange"

    @classproperty
    def ripeness_stages(cls) -> dict[FruitCuttingStage, RipenessStage | None]:
        return {FruitCuttingStage.REFERENCE: None}

    @classproperty
    def part_types(cls) -> dict[FruitCuttingTissue, type[FruitPart]]:
        return {
            FruitCuttingTissue.RIND: Peel,
            FruitCuttingTissue.PULP: CitrusSegment,
        }


@dataclass(kw_only=True)
class FruitCuttingPeach(FruitCuttingFruit[Peach]):
    """
    A peach: peel, flesh, a fixed stone and a stem.
    """

    @classproperty
    def generator_name(cls) -> str:
        return "peach"

    @classproperty
    def ripeness_stages(cls) -> dict[FruitCuttingStage, RipenessStage | None]:
        return {FruitCuttingStage.REFERENCE: None}

    @classproperty
    def part_types(cls) -> dict[FruitCuttingTissue, type[FruitPart]]:
        return {
            FruitCuttingTissue.PEEL: Peel,
            FruitCuttingTissue.PULP: Flesh,
            FruitCuttingTissue.STONE: Pit,
            FruitCuttingTissue.STEM: Stem,
        }


@dataclass(kw_only=True)
class FruitCuttingStrawberry(FruitCuttingFruit[Strawberry]):
    """
    A strawberry: an outer layer, flesh and a central pith.
    """

    @classproperty
    def generator_name(cls) -> str:
        return "strawberry"

    @classproperty
    def ripeness_stages(cls) -> dict[FruitCuttingStage, RipenessStage | None]:
        return {FruitCuttingStage.REFERENCE: None}

    @classproperty
    def part_types(cls) -> dict[FruitCuttingTissue, type[FruitPart]]:
        return {
            FruitCuttingTissue.PEEL: Peel,
            FruitCuttingTissue.PULP: Flesh,
            FruitCuttingTissue.PITH: Pith,
        }


# %% Record


@dataclass(kw_only=True)
class FruitCuttingMaterial:
    """
    The material values a sample was simulated with for one tissue, each drawn from the
    range its template gives.
    """

    tissue: FruitCuttingTissue
    """
    The tissue the values belong to.
    """

    mass_density: float | None = None
    """
    The mass density in kilograms per cubic metre, ``None`` for a tissue simulated as a fixed
    rigid body.
    """

    youngs_modulus: float | None = None
    """
    Young's modulus in megapascals, ``None`` for a tissue simulated as a rigid body.
    """

    poissons_ratio: float | None = None
    """
    Poisson's ratio, ``None`` for a tissue simulated as a rigid body.
    """

    @classmethod
    def from_json(cls, *, tissue: FruitCuttingTissue, data: dict[str, Any]) -> Self:
        """
        :param tissue: The tissue the values belong to.
        :param data: The tissue's entry in the record's ``materials``.
        :return: The tissue's material values.
        """
        return cls(
            tissue=tissue,
            mass_density=data.get(FruitCuttingRecordKey.DENSITY),
            youngs_modulus=data.get(FruitCuttingRecordKey.YOUNGS_MODULUS),
            poissons_ratio=data.get(FruitCuttingRecordKey.POISSONS_RATIO),
        )

    @classproperty
    def pascals_per_megapascal(cls) -> float:
        """
        :return: The pascals in one megapascal, the unit of :attr:`youngs_modulus`.
        """
        return 1.0e6

    def to_mass_density(self) -> MassDensity | None:
        """
        :return: The mass density of the tissue, ``None`` if the record gives none.
        """
        if self.mass_density is None:
            return None
        return MassDensity(value=self._point(value=self.mass_density))

    def to_material_elasticity(self) -> MaterialElasticity | None:
        """
        :return: The elasticity of the tissue, ``None`` if the record gives no elastic
            constants.
        """
        if self.youngs_modulus is None or self.poissons_ratio is None:
            return None
        return MaterialElasticity(
            youngs_modulus=self._point(
                value=self.youngs_modulus * self.pascals_per_megapascal
            ),
            poissons_ratio=self._point(value=self.poissons_ratio),
        )

    @staticmethod
    def _point(*, value: float) -> SimpleInterval:
        """
        :param value: A value the sample was simulated with.
        :return: The interval holding only ``value``: a sample is one draw, not a range.
        """
        return SimpleInterval.from_data(
            lower=value, upper=value, left=Bound.CLOSED, right=Bound.CLOSED
        )


@dataclass(kw_only=True)
class FruitCuttingRigidBody:
    """
    A part of a sample simulated as a rigid body, such as a seed or a pit.
    """

    tissue: FruitCuttingTissue
    """
    The tissue the rigid body is made of.
    """

    prim_path: str
    """
    The path of the rigid body's prim in the sample's model.
    """

    @classmethod
    def from_json(cls, *, data: dict[str, Any]) -> Self:
        """
        :param data: One entry of the record's ``rigid_bodies``.
        :return: The rigid body.
        """
        return cls(
            tissue=FruitCuttingTissue(data[FruitCuttingRecordKey.MATERIAL]),
            prim_path=data[FruitCuttingRecordKey.PATH],
        )


@dataclass(kw_only=True)
class FruitCuttingSample:
    """
    The record of one sample: which fruit it is, at which stage, and the material values
    of its tissues.
    """

    fruit: FruitCuttingFruit
    """
    The fruit the sample is, at the stage it was drawn at.
    """

    seed: int
    """
    The seed of the generator's random stream.
    """

    index: int
    """
    The index of the sample among those drawn with :attr:`seed`.
    """

    materials: list[FruitCuttingMaterial]
    """
    The material values of each tissue, in the order the tissue ids of the model's
    meshes count them from 1.
    """

    rigid_bodies: list[FruitCuttingRigidBody]
    """
    The parts simulated as rigid bodies.
    """

    @classmethod
    def from_json(cls, *, data: dict[str, Any]) -> Self:
        """
        :param data: The record as JSON data.
        :return: The sample the record describes.
        """
        materials = data[FruitCuttingRecordKey.MATERIALS]
        return cls(
            fruit=FruitCuttingFruit.from_json(data=data),
            seed=data[FruitCuttingRecordKey.SEED],
            index=data[FruitCuttingRecordKey.INDEX],
            materials=[
                FruitCuttingMaterial.from_json(
                    tissue=FruitCuttingTissue(name), data=materials[name]
                )
                for name in data[FruitCuttingRecordKey.MATERIAL_ORDER]
            ],
            rigid_bodies=[
                FruitCuttingRigidBody.from_json(data=rigid_body)
                for rigid_body in data[FruitCuttingRecordKey.RIGID_BODIES]
            ],
        )

    @property
    def name(self) -> str:
        """
        :return: The name of the sample, such as ``apple_2026_0000``: its fruit, its
            seed and its index.
        """
        return f"{self.fruit.generator_name}_{self.seed}_{self.index:04d}"

    def material_with_tissue_id(self, *, tissue_id: int) -> FruitCuttingMaterial:
        """
        :param tissue_id: A tissue id a mesh of the model gives its faces.
        :return: The material values of that tissue.
        :raises UnknownTissueId: If the record has no tissue with that id.
        """
        if not 1 <= tissue_id <= len(self.materials):
            raise UnknownTissueId(sample=self, tissue_id=tissue_id)
        return self.materials[tissue_id - 1]

    def tissue_material(self, *, tissue: FruitCuttingTissue) -> FruitCuttingMaterial:
        """
        :param tissue: One of the sample's tissues.
        :return: Its material values.
        """
        [material] = [
            material for material in self.materials if material.tissue is tissue
        ]
        return material
