"""
The exceptions raised by distributions.
"""

from __future__ import annotations

from dataclasses import dataclass

from typing_extensions import Any, TYPE_CHECKING

from krrood.probabilistic_models.exceptions import ProbabilisticModelException

if TYPE_CHECKING:
    from krrood.random_events.interval import SimpleInterval
    from krrood.random_events.product_algebra import Event

    from krrood.probabilistic_models.probabilistic_model import ProbabilisticModel


@dataclass(kw_only=True)
class ProbabilisticCircuitRequiredError(ProbabilisticModelException):
    """
    Exception raised when a distribution is asked for something whose answer only a
    probabilistic circuit can represent.
    """

    model: ProbabilisticModel
    """
    The distribution that was asked.
    """

    def error_message(self) -> str:
        return (
            f"{self.model} cannot answer this with a distribution of its own, since the "
            f"answer needs a probabilistic circuit."
        )

    def suggest_correction(self) -> str:
        return "Wrap the distribution into a probabilistic circuit and ask the circuit."


@dataclass(kw_only=True)
class EventIsNotABoxError(ProbabilisticCircuitRequiredError):
    """
    Exception raised when a model is asked to confine itself to something other than a
    single box.

    A box is one simple interval per variable. Anything wider leaves a shape no single
    truncated distribution describes.
    """

    event: Event
    """
    What it was asked to confine itself to.
    """

    def error_message(self) -> str:
        """
        :meth:`ProbabilisticCircuitRequiredError.error_message` naming the event that is
        not one box.
        """
        return f"{self.event} is not one box, so {self.model} cannot be confined to it."

    def suggest_correction(self) -> str:
        """
        :meth:`ProbabilisticCircuitRequiredError.suggest_correction`, offering a single
        box as well.
        """
        return (
            "Confine it to one simple interval per variable, or wrap the distribution "
            "into a probabilistic circuit and confine the circuit."
        )


@dataclass(kw_only=True)
class InvalidMomentOrderError(ProbabilisticModelException, ValueError):
    """
    Exception raised when a moment is asked for an order that is not a whole number or
    is negative.
    """

    order: Any
    """
    The order that was asked for.
    """

    def error_message(self) -> str:
        return f"There is no moment of order {self.order}."

    def suggest_correction(self) -> str:
        return "Ask for an order that is a whole number and not negative."


@dataclass(kw_only=True)
class NegativeDensityError(ProbabilisticModelException, ValueError):
    """
    Raised when a line is given as the density over an interval that is negative at a
    bound of the interval or has no mass on it.
    """

    anchor: float
    """
    The value of the variable the line is given at.
    """

    height: float
    """
    The value of the line at the anchor.
    """

    slope: float
    """
    The slope of the line.
    """

    interval: SimpleInterval
    """
    The interval the line is the density on.
    """

    def error_message(self) -> str:
        return (
            f"The line {self.height} + {self.slope} (x - {self.anchor}) is no density on "
            f"{self.interval}: it is negative at a bound or integrates to zero."
        )

    def suggest_correction(self) -> str:
        return "Give a line that is non-negative on the interval and positive somewhere on it."
