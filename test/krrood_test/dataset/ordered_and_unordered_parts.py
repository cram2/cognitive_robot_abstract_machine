"""
Relations whose declared collection type decides whether the order of their parts
carries meaning: the courses of a menu are a list, the garnishes of a plate a set.
"""

from __future__ import annotations

from abc import ABC
from dataclasses import dataclass, field

import numpy as np

# %% the courses of a menu, in the order they are served


@dataclass(kw_only=True)
class Dish(ABC):
    """
    A dish of a menu, of which only its concrete kinds are ever served.
    """

    calories: float
    """
    The energy of the dish, in kilocalories.
    """


@dataclass(kw_only=True)
class Starter(Dish):
    """
    A light course before the main course.
    """


@dataclass(kw_only=True)
class MainCourse(Dish):
    """
    The central course of a menu.
    """

    portion: float
    """
    The weight of the portion, in grams.
    """


@dataclass(kw_only=True)
class Dessert(Dish):
    """
    A sweet course after the main course.
    """

    sugar: float
    """
    The sugar in the dessert, in grams.
    """


@dataclass(kw_only=True)
class Menu:
    """
    A menu whose price grows with the number of its courses.
    """

    price: float
    """
    The price of the menu, in euros.
    """

    courses: list[Dish]
    """
    The courses, in the order they are served.
    """


# %% the garnishes of a plate, in no order


@dataclass(kw_only=True, eq=False)
class Garnish(ABC):
    """
    Something put on a plate for its look, of which only its concrete kinds are used.
    """

    weight: float
    """
    The weight of the garnish, in grams.
    """


@dataclass(kw_only=True, eq=False)
class Herb(Garnish):
    """
    A sprig of a herb.
    """


@dataclass(kw_only=True, eq=False)
class Flower(Garnish):
    """
    An edible flower.
    """

    petal_count: float
    """
    The number of petals of the flower.
    """


@dataclass(kw_only=True, eq=False)
class Seed(Garnish):
    """
    A roasted seed.
    """


@dataclass(kw_only=True, eq=False)
class Peel(Garnish):
    """
    A strip of the peel of a fruit.
    """


@dataclass(kw_only=True)
class Plate:
    """
    A plate whose diameter grows with the number of garnishes on it.
    """

    diameter: float
    """
    The diameter of the plate, in centimetres.
    """

    garnishes: set[Garnish]
    """
    The garnishes on the plate.
    """


# %% the menus of a restaurant, each with its courses in order


@dataclass(kw_only=True)
class Restaurant:
    """
    A restaurant whose number of seats grows with the number of menus it offers.
    """

    seats: float
    """
    The number of seats of the restaurant.
    """

    menus: list[Menu]
    """
    The menus the restaurant offers, in the order of its menu card.
    """


@dataclass(kw_only=True, eq=False)
class Tray:
    """
    A tray that holds the courses of one guest.
    """

    weight: float
    """
    The weight of the tray.
    """

    courses: list[Dish]
    """
    The courses, in the order they are eaten.
    """


@dataclass(kw_only=True)
class TrayRack:
    """
    A rack that holds trays in no order.
    """

    height: float
    """
    The height of the rack.
    """

    trays: set[Tray]
    """
    The trays.
    """


# %% the two services of a banquet, each with its courses in order


@dataclass(kw_only=True)
class Banquet:
    """
    A banquet that serves courses twice, so it has two ordered relations.
    """

    guests: float
    """
    The number of guests.
    """

    lunch_courses: list[Dish]
    """
    The courses at lunch, in the order they are served.
    """

    dinner_courses: list[Dish]
    """
    The courses at dinner, in the order they are served.
    """


# %% relations of immutable collections, and one of an optional part


@dataclass(kw_only=True)
class PrintedMenu:
    """
    A menu whose courses cannot be changed any more.
    """

    price: float
    """
    The price of the menu, in euros.
    """

    courses: tuple[Dish, ...]
    """
    The courses, in the order they are served.
    """


@dataclass(kw_only=True)
class SealedPlate:
    """
    A plate whose garnishes cannot be changed any more.
    """

    diameter: float
    """
    The diameter of the plate, in centimetres.
    """

    garnishes: frozenset[Garnish]
    """
    The garnishes on the plate.
    """


@dataclass(kw_only=True)
class PrintedMenuCard:
    """
    A menu card whose menus cannot be changed any more.
    """

    weight: float
    """
    The weight of the card, in grams.
    """

    menus: tuple[Menu, ...]
    """
    The menus on the card, in order.
    """


@dataclass(kw_only=True)
class Reception:
    """
    A reception that serves snacks and may serve a menu.
    """

    guests: float
    """
    The number of guests.
    """

    snacks: list[Dish]
    """
    The snacks, in the order they are served.
    """

    menu: Menu | None
    """
    The menu served after the snacks, if any.
    """


@dataclass(kw_only=True)
class WalkInReception:
    """
    A reception that serves snacks, and a menu only if one was ordered.
    """

    guests: float
    """
    The number of guests.
    """

    snacks: list[Dish]
    """
    The snacks, in the order they are served.
    """

    menu: Menu | None = None
    """
    The menu ordered, if any.
    """


# %% fields a relational circuit does not model as relations


@dataclass(kw_only=True)
class TaggedMenu:
    """
    A menu with tags and extras, which its writer may leave out.
    """

    price: float
    """
    The price of the menu, in euros.
    """

    courses: list[Dish]
    """
    The courses, in the order they are served.
    """

    tags: list[str] = field(default_factory=list)
    """
    The words the menu is found by.
    """

    extras: list[Dish] = field(default_factory=list)
    """
    The dishes served besides the courses.
    """


@dataclass(kw_only=True)
class DishOfTheDay:
    """
    An offer of one dish of any kind.
    """

    price: float
    """
    The price of the dish, in euros.
    """

    dish: Dish
    """
    The dish offered.
    """


# %% making menus, plates and restaurants


@dataclass(kw_only=True)
class Kitchen:
    """
    Writes menus that serve a starter or not, then a main course, then a dessert or not,
    garnishes plates with herbs and flowers, and opens restaurants offering menus.
    """

    price_per_course: float = 10.0
    """
    How much a menu costs for every course in it, in euros.
    """

    centimetres_per_garnish: float = 2.0
    """
    How much wider a plate is for every garnish on it, in centimetres.
    """

    seats_per_menu: float = 20.0
    """
    How many more seats a restaurant has for every menu it offers.
    """

    def menus(self, *, count: int, seed: int) -> list[Menu]:
        """
        :param count: The number of menus.
        :param seed: The seed of the random draws.
        :return: Menus cycling through a main course alone, with a starter, with a
            dessert and with both.
        """
        generator = np.random.default_rng(seed)
        return [
            self.menu(
                number_of_starters=index % 2,
                serves_dessert=index % 4 >= 2,
                generator=generator,
            )
            for index in range(count)
        ]

    def menus_of_starters(
        self, *, largest_number_of_starters: int, seed: int
    ) -> list[Menu]:
        """
        :param largest_number_of_starters: The most starters a menu serves.
        :param seed: The seed of the random draws.
        :return: Three menus of every number of starters up to the largest, each
            followed by a main course and no dessert.
        """
        generator = np.random.default_rng(seed)
        return [
            self.menu(
                number_of_starters=number_of_starters,
                serves_dessert=False,
                generator=generator,
            )
            for number_of_starters in range(largest_number_of_starters + 1)
            for _ in range(3)
        ]

    def menu(
        self,
        *,
        number_of_starters: int,
        serves_dessert: bool,
        generator: np.random.Generator,
    ) -> Menu:
        """
        :param number_of_starters: How many starters come before the main course.
        :param serves_dessert: Whether a dessert comes after the main course.
        :param generator: Where the random draws come from.
        :return: The menu, its courses in the order they are served.
        """
        courses: list[Dish] = [
            Starter(calories=float(generator.uniform(100.0, 200.0)))
            for _ in range(number_of_starters)
        ]
        courses.append(
            MainCourse(
                calories=float(generator.uniform(500.0, 800.0)),
                portion=float(generator.uniform(250.0, 400.0)),
            )
        )
        if serves_dessert:
            courses.append(
                Dessert(
                    calories=float(generator.uniform(200.0, 400.0)),
                    sugar=float(generator.uniform(20.0, 40.0)),
                )
            )
        return Menu(
            price=self.price_per_course * len(courses)
            + float(generator.uniform(0.0, 1.0)),
            courses=courses,
        )

    def plates(self, *, count: int, seed: int) -> list[Plate]:
        """
        :param count: The number of plates.
        :param seed: The seed of the random draws.
        :return: Plates of one or two herbs and none to two flowers each.
        """
        generator = np.random.default_rng(seed)
        plates = []
        for index in range(count):
            garnishes: set[Garnish] = {
                Herb(weight=float(generator.uniform(0.5, 1.0)))
                for _ in range(1 + index % 2)
            }
            garnishes |= {
                Flower(
                    weight=float(generator.uniform(0.1, 0.3)),
                    petal_count=float(generator.integers(4, 9)),
                )
                for _ in range((index // 2) % 3)
            }
            plates.append(
                Plate(
                    diameter=self.centimetres_per_garnish * len(garnishes)
                    + float(generator.uniform(20.0, 21.0)),
                    garnishes=garnishes,
                )
            )
        return plates

    def plates_of_four_kinds(
        self, *, largest_number_of_a_kind: int, count: int, seed: int
    ) -> list[Plate]:
        """
        :param largest_number_of_a_kind: The most garnishes of one kind on a plate.
        :param count: The number of plates.
        :param seed: The seed of the random draws.
        :return: Plates of herbs, flowers, seeds and peels, the first plate with the
            largest number of every kind.
        """
        generator = np.random.default_rng(seed)
        numbers_of_kinds = generator.integers(
            0, largest_number_of_a_kind + 1, size=(count, 4)
        )
        numbers_of_kinds[0] = largest_number_of_a_kind
        return [
            Plate(
                diameter=float(generator.uniform(20.0, 30.0)),
                garnishes={
                    *(Herb(weight=float(generator.random())) for _ in range(herbs)),
                    *(
                        Flower(weight=float(generator.random()), petal_count=5.0)
                        for _ in range(flowers)
                    ),
                    *(Seed(weight=float(generator.random())) for _ in range(seeds)),
                    *(Peel(weight=float(generator.random())) for _ in range(peels)),
                },
            )
            for herbs, flowers, seeds, peels in numbers_of_kinds
        ]

    def restaurants(self, *, count: int, seed: int) -> list[Restaurant]:
        """
        :param count: The number of restaurants.
        :param seed: The seed of the random draws.
        :return: Restaurants offering two or three menus of the kinds
            :meth:`menus` writes.
        """
        generator = np.random.default_rng(seed)
        restaurants = []
        for index in range(count):
            menus = self.menus(
                count=2 + index % 2, seed=int(generator.integers(0, 2**31))
            )
            restaurants.append(
                Restaurant(
                    seats=self.seats_per_menu * len(menus)
                    + float(generator.uniform(0.0, 5.0)),
                    menus=menus,
                )
            )
        return restaurants

    def banquets(self, *, count: int, seed: int) -> list[Banquet]:
        """
        :param count: The number of banquets.
        :param seed: The seed of the random draws.
        :return: Banquets of a starter and a main course at lunch and at dinner, where
            every second lunch serves the main course first and no dinner does.
        """
        generator = np.random.default_rng(seed)
        banquets = []
        for index in range(count):
            lunch, dinner = (
                self.menu(
                    number_of_starters=1, serves_dessert=False, generator=generator
                )
                for _ in range(2)
            )
            if index % 2:
                lunch.courses.reverse()
            banquets.append(
                Banquet(
                    guests=float(generator.uniform(20.0, 100.0)),
                    lunch_courses=lunch.courses,
                    dinner_courses=dinner.courses,
                )
            )
        return banquets
