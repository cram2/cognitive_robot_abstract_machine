"""
Images of colour pixels, and drawing on them.
"""

from __future__ import annotations

from dataclasses import astuple, dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from krrood_image.color import Color
from krrood_image.coordinates import (
    ImageBox,
    ImagePoint,
    PixelLocation,
    PixelBox,
    ImageResolution,
)

# %% a colour image


@dataclass(frozen=True, eq=False, kw_only=True)
class ColorImage:
    """
    An image of red, green and blue bytes, rows by columns by channel.

    Drawing returns a new image and leaves this one as it was.
    """

    pixels: NDArray[np.uint8]
    """
    The bytes, rows by columns by channel: the pixel at a :class:`PixelLocation`
    ``location`` is ``pixels[location.row, location.column]``.
    """

    @classmethod
    def uniform(cls, *, resolution: ImageResolution, color: Color) -> ColorImage:
        """
        :param resolution: The size.
        :param color: What every pixel is set to.
        :return: An image that size of one colour.
        """
        channels = tuple(color.to_red_green_blue_bytes())
        return cls(
            pixels=np.full(
                (resolution.height, resolution.width, len(channels)),
                channels,
                dtype=np.uint8,
            )
        )

    @property
    def resolution(self) -> ImageResolution:
        """
        The size of this image.
        """
        height, width = self.pixels.shape[:2]
        return ImageResolution(width=width, height=height)

    def pasted(self, *, picture: ColorImage, into: ImageBox[float]) -> ColorImage:
        """
        :param picture: What to paste.
        :param into: Where, and how big; what leaves the image is cropped.
        :return: A copy with the picture resized into the box.
        """
        result = self.pixels.copy()
        box = PixelBox.nearest(box=into)
        shown = box.visible_part(resolution=self.resolution)
        if box.is_empty or shown.is_empty:
            return ColorImage(pixels=result)
        resized = cv2.resize(
            picture.pixels, (box.width, box.height), interpolation=cv2.INTER_AREA
        )
        result[shown.top : shown.bottom, shown.left : shown.right] = resized[
            shown.top - box.top : shown.bottom - box.top,
            shown.left - box.left : shown.right - box.left,
        ]
        return ColorImage(pixels=result)

    def fitted(self, *, picture: ColorImage, into: ImageBox[float]) -> ColorImage:
        """
        :param picture: What to paste.
        :param into: The room it may take.
        :return: A copy with the picture pasted as large as it goes into the room
            without distorting it, centred there.
        """
        resolution = picture.resolution
        return self.pasted(
            picture=picture,
            into=into.largest_centred(
                aspect_ratio=resolution.width / resolution.height
            ),
        )

    def dimmed(self, *, by: float) -> ColorImage:
        """
        :param by: How far towards white, from zero to one.
        :return: A copy faded towards white.
        """
        white = np.iinfo(np.uint8).max
        faded = self.pixels.astype(np.float32) * (1.0 - by) + white * by
        return ColorImage(pixels=np.clip(faded + 0.5, 0, white).astype(np.uint8))

    def blended(self, *, other: ColorImage, weight: float) -> ColorImage:
        """
        :param other: The image shown when the weight is one.
        :param weight: How much of the other image shows, from zero to one.
        :return: A mix of this image and the other.
        """
        mixed = (
            self.pixels.astype(np.float32) * (1.0 - weight)
            + other.pixels.astype(np.float32) * weight
        )
        white = np.iinfo(np.uint8).max
        return ColorImage(pixels=np.clip(mixed + 0.5, 0, white).astype(np.uint8))

    def framed(
        self, *, around: ImageBox[float], color: Color, thickness: int = 3
    ) -> ColorImage:
        """
        :param around: The box.
        :param color: What the outline is drawn in.
        :param thickness: Pixels the outline is thick.
        :return: A copy with the box outlined.
        """
        return self._rectangle_drawn(around=around, color=color, thickness=thickness)

    def filled(self, *, around: ImageBox[float], color: Color) -> ColorImage:
        """
        :param around: The box.
        :param color: What it is painted in.
        :return: A copy with the box painted over.
        """
        return self._rectangle_drawn(around=around, color=color, thickness=cv2.FILLED)

    def _rectangle_drawn(
        self, *, around: ImageBox[float], color: Color, thickness: int
    ) -> ColorImage:
        """
        :param around: The box.
        :param color: What it is drawn in.
        :param thickness: Pixels the outline is thick, or :data:`cv2.FILLED`.
        :return: A copy with the box drawn on it.
        """
        result = self.pixels.copy()
        box = PixelBox.nearest(box=around)
        cv2.rectangle(
            result,
            astuple(box.lower),
            astuple(box.upper),
            tuple(color.to_red_green_blue_bytes()),
            thickness,
        )
        return ColorImage(pixels=result)

    def lined(
        self,
        *,
        start: ImagePoint[float],
        end: ImagePoint[float],
        color: Color,
        thickness: int = 2,
    ) -> ColorImage:
        """
        :param start: Where the line starts.
        :param end: Where it ends.
        :param color: What it is drawn in.
        :param thickness: Pixels it is thick.
        :return: A copy with a straight line drawn on it.
        """
        result = self.pixels.copy()
        cv2.line(
            result,
            astuple(PixelLocation.nearest(point=start)),
            astuple(PixelLocation.nearest(point=end)),
            tuple(color.to_red_green_blue_bytes()),
            thickness,
            cv2.LINE_AA,
        )
        return ColorImage(pixels=result)

    def arrowed(
        self,
        *,
        start: ImagePoint[float],
        end: ImagePoint[float],
        color: Color,
        thickness: int = 2,
        head_length: float = 12.0,
    ) -> ColorImage:
        """
        :param start: Where the arrow starts.
        :param end: Where its head is.
        :param color: What it is drawn in.
        :param thickness: Pixels it is thick.
        :param head_length: Pixels the head is long, at most half the arrow.
        :return: A copy with an arrow drawn on it.
        """
        result = self.pixels.copy()
        length = max(np.hypot(end.x - start.x, end.y - start.y), 1.0)
        cv2.arrowedLine(
            result,
            astuple(PixelLocation.nearest(point=start)),
            astuple(PixelLocation.nearest(point=end)),
            tuple(color.to_red_green_blue_bytes()),
            thickness,
            cv2.LINE_AA,
            tipLength=min(head_length / length, 0.5),
        )
        return ColorImage(pixels=result)
