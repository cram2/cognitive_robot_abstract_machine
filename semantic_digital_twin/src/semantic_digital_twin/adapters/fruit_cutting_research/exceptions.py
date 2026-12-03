"""
The exceptions raised while parsing a sample of the fruit-cutting generator.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass

from typing_extensions import TYPE_CHECKING

from krrood.exceptions import DataclassException

if TYPE_CHECKING:
    from semantic_digital_twin.adapters.fruit_cutting_research.schema import (
        FruitCuttingFruit,
        FruitCuttingSample,
        FruitCuttingTissue,
    )

# %% Exceptions


@dataclass(kw_only=True)
class UnknownTissueId(DataclassException):
    """
    Raised when a mesh of a sample's model gives its faces a tissue id the sample's
    record has no tissue for.
    """

    sample: FruitCuttingSample
    """
    The sample whose record lacks the tissue.
    """

    tissue_id: int
    """
    The tissue id, counted from 1.
    """

    def error_message(self) -> str:
        return (
            f"The model of sample {self.sample.name} uses tissue id {self.tissue_id}, "
            f"but its record lists only {len(self.sample.materials)} tissues."
        )

    def suggest_correction(self) -> str:
        return (
            "Check that the record sample.json belongs to the model fruit.usdz beside "
            "it."
        )


@dataclass(kw_only=True)
class PrimWithoutSinglePart(DataclassException):
    """
    Raised when the tissues a prim of a sample's model is made of do not make up exactly
    one part of the fruit, so the prim cannot become a part.
    """

    sample: FruitCuttingSample
    """
    The sample the prim belongs to.
    """

    prim_path: str
    """
    The path of the prim.
    """

    tissues: list[FruitCuttingTissue]
    """
    The tissues the prim is made of.
    """

    def error_message(self) -> str:
        return (
            f"The prim {self.prim_path} of sample {self.sample.name} is made of "
            f"{[str(tissue) for tissue in self.tissues]}, which do not make up exactly "
            f"one part."
        )

    def suggest_correction(self) -> str:
        return (
            "Give the tissue a part type in the part_types of the sample's "
            "FruitCuttingFruit, or check that the prim holds a single part."
        )


@dataclass(kw_only=True)
class UnknownFruitCuttingFruit(DataclassException):
    """
    Raised when a sample's record names a fruit that no :class:`FruitCuttingFruit` has
    as its generator name.
    """

    generator_name: str
    """
    The name the record gives the fruit.
    """

    def error_message(self) -> str:
        return (
            f"No fruit of the fruit-cutting generator is named {self.generator_name!r}."
        )

    def suggest_correction(self) -> str:
        return (
            "Add a subclass of FruitCuttingFruit for the generator's template of that "
            "fruit."
        )


@dataclass(kw_only=True)
class StageUnknownToFruit(DataclassException):
    """
    Raised when a fruit is drawn at a ripening stage its template does not have, such as
    a banana at an avocado's ``firm`` stage.
    """

    fruit: FruitCuttingFruit
    """
    The fruit at the stage it does not have.
    """

    def error_message(self) -> str:
        return (
            f"The {self.fruit.generator_name} has no stage {str(self.fruit.stage)!r}, "
            f"only {[str(stage) for stage in self.fruit.ripeness_stages]}."
        )

    def suggest_correction(self) -> str:
        return (
            "Add the stage to the ripeness_stages of the fruit's FruitCuttingFruit, with "
            "the ripeness stage it leaves the fruit at."
        )
