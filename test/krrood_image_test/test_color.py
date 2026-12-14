"""
Tests for reading and writing a color as a hexadecimal string.
"""

import pytest

from krrood_image.color import Color
from krrood_image.exceptions import MalformedHexadecimalColor

# %% reading a hexadecimal string


def test_a_hexadecimal_string_names_one_channel_per_pair_of_digits():
    """
    Each pair of hexadecimal digits is read as one channel, red first.
    """
    color = Color.from_hexadecimal(hexadecimal_color="#4080C0")
    assert color.to_red_green_blue() == pytest.approx(
        (0x40 / 255, 0x80 / 255, 0xC0 / 255)
    )


def test_a_hexadecimal_string_without_an_opacity_pair_is_fully_opaque():
    """
    Three pairs of digits leave the opacity at that of the default colour.
    """
    assert (
        Color.from_hexadecimal(hexadecimal_color="#4080C0").opacity == Color().opacity
    )


def test_a_fourth_pair_of_digits_names_the_opacity():
    """
    A fourth pair of digits is read as the opacity.
    """
    assert Color.from_hexadecimal(hexadecimal_color="#4080C020").opacity == 0x20 / 255


def test_the_leading_hash_is_optional():
    """
    The same digits name the same colour with or without the leading ``#``.
    """
    assert Color.from_hexadecimal(hexadecimal_color="4080C0") == Color.from_hexadecimal(
        hexadecimal_color="#4080C0"
    )


def test_a_hexadecimal_string_is_read_regardless_of_the_case_it_is_written_in():
    """
    Lower and upper case hexadecimal digits name the same colour.
    """
    assert Color.from_hexadecimal(
        hexadecimal_color="#4080c0"
    ) == Color.from_hexadecimal(hexadecimal_color="#4080C0")


# %% rejecting what is not a hexadecimal string


@pytest.mark.parametrize(
    "malformed", ["#4080C", "#4080C0F", "", "#", "#4080GG", "#4080C0 "]
)
def test_a_string_that_is_not_a_color_is_rejected(malformed):
    """
    A malformed literal that is read as a color silently draws the wrong thing, so it
    has to be refused where it is read.
    """
    with pytest.raises(MalformedHexadecimalColor):
        Color.from_hexadecimal(hexadecimal_color=malformed)


# %% writing a hexadecimal string


def test_a_color_read_from_a_hexadecimal_string_is_written_back_as_that_string():
    """
    Writing a colour read from a hexadecimal string gives the same string back.
    """
    literal = "#4080C0"
    assert Color.from_hexadecimal(hexadecimal_color=literal).to_hexadecimal() == literal


def test_the_written_hexadecimal_string_leaves_out_the_opacity():
    """
    :meth:`Color.to_hexadecimal` is the counterpart of :meth:`Color.to_red_green_blue`,
    so a translucent color is written as the same three channels an opaque one is.
    """
    translucent = Color.from_hexadecimal(hexadecimal_color="#4080C020")
    assert (
        translucent.to_hexadecimal()
        == Color.from_hexadecimal(hexadecimal_color="#4080C0").to_hexadecimal()
    )


# %% colors as set and dictionary members


def test_equal_colors_are_one_and_the_same_set_member():
    """
    Two colours read from the same string hash alike, so a set holds them once.
    """
    assert (
        len(
            {
                Color.from_hexadecimal(hexadecimal_color="#4080C0"),
                Color.from_hexadecimal(hexadecimal_color="#4080C0"),
            }
        )
        == 1
    )


def test_colors_differing_only_in_opacity_are_told_apart():
    """
    Opacity is part of a colour's identity, so a set keeps both colours apart.
    """
    assert (
        len(
            {
                Color.from_hexadecimal(hexadecimal_color="#4080C0"),
                Color.from_hexadecimal(hexadecimal_color="#4080C020"),
            }
        )
        == 2
    )


# %% writing the bytes of a pixel


def test_each_channel_becomes_the_byte_its_hexadecimal_digits_name():
    """
    The bytes of a pixel are the same numbers its hexadecimal string names.
    """
    assert Color.from_hexadecimal(
        hexadecimal_color="#4080C0"
    ).to_red_green_blue_bytes() == bytes([0x40, 0x80, 0xC0])


def test_the_pixel_bytes_leave_out_the_opacity():
    """
    A pixel stores no opacity, so a translucent colour gives the bytes of its opaque
    counterpart.
    """
    translucent = Color.from_hexadecimal(hexadecimal_color="#4080C020")
    assert (
        translucent.to_red_green_blue_bytes()
        == Color.from_hexadecimal(hexadecimal_color="#4080C0").to_red_green_blue_bytes()
    )
