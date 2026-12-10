"""
Classifying the raw Sage10k object types into :class:`ObjectType` categories and shelf
membership.
"""

from __future__ import annotations

from dataclasses import dataclass

from experiments.shelf_generation_experiments.utils import ObjectType


# %% object type classification
@dataclass(frozen=True, kw_only=True)
class ClassificationRule:
    """
    Maps one :class:`ObjectType` category onto the keywords that identify it in a raw
    sage10k ``object_type`` string.
    """

    object_type: ObjectType
    """
    The category this rule's keywords identify.
    """

    keywords: tuple[str, ...]
    """
    Substrings that, when found in a normalized raw type string, identify
    :attr:`object_type`.
    """


@dataclass(frozen=True, kw_only=True)
class ObjectTypeClassifier:
    """
    Maps the free-form, near-instance-specific ``object_type`` strings found in the raw
    sage10k dataset (e.g. ``"book2"``, ``"bookchair8eba7fdc"``) onto the generalized
    :class:`ObjectType` categories.

    Matching is a case-insensitive, ordered keyword lookup: the raw string is tested
    against each rule's keywords in turn, and the first rule with a matching keyword
    wins. Furniture/surface categories (shelf, table, desk, ...) are checked before
    small-item categories, since the dataset frequently names an item together with the
    furniture it sits on (e.g. ``"bookshelf"``, ``"candletable"``) and the furniture is
    usually the more useful category for scene- layout purposes. This is a best-effort
    heuristic, not a guaranteed- correct classification -- raw strings that combine two
    plausible categories in an unusual order may be mapped to the "wrong" one.
    """

    rules: tuple[ClassificationRule, ...] = (
        # -- Furniture -----------------------------------------------------
        ClassificationRule(object_type=ObjectType.WORKBENCH, keywords=("workbench",)),
        ClassificationRule(
            object_type=ObjectType.DISPLAYCASE, keywords=("displaycase", "showcase")
        ),
        ClassificationRule(
            object_type=ObjectType.WARDROBE, keywords=("wardrobe", "closet")
        ),
        ClassificationRule(object_type=ObjectType.DRESSER, keywords=("dresser",)),
        ClassificationRule(object_type=ObjectType.LOCKER, keywords=("locker",)),
        ClassificationRule(object_type=ObjectType.PANTRY, keywords=("pantry",)),
        ClassificationRule(object_type=ObjectType.VANITY, keywords=("vanity",)),
        ClassificationRule(object_type=ObjectType.NIGHTSTAND, keywords=("nightstand",)),
        ClassificationRule(
            object_type=ObjectType.SIDEBOARD,
            keywords=("sideboard", "console", "credenza"),
        ),
        ClassificationRule(
            object_type=ObjectType.SHELF,
            keywords=("shelf", "shelv", "rack", "bookcase"),
        ),
        ClassificationRule(object_type=ObjectType.CABINET, keywords=("cabinet",)),
        ClassificationRule(object_type=ObjectType.DESK, keywords=("desk",)),
        ClassificationRule(
            object_type=ObjectType.COUNTER, keywords=("counter", "countertop")
        ),
        ClassificationRule(object_type=ObjectType.SOFA, keywords=("sofa", "couch")),
        ClassificationRule(object_type=ObjectType.BENCH, keywords=("bench",)),
        ClassificationRule(object_type=ObjectType.BED, keywords=("bed", "crib")),
        ClassificationRule(
            object_type=ObjectType.CHAIR,
            keywords=("chair", "stool", "armchair", "ottoman", "pouf", "barstool"),
        ),
        ClassificationRule(object_type=ObjectType.TABLE, keywords=("table", "island")),
        ClassificationRule(object_type=ObjectType.CART, keywords=("cart", "trolley")),
        ClassificationRule(object_type=ObjectType.CRATE, keywords=("crate", "pallet")),
        ClassificationRule(object_type=ObjectType.TOOLBOX, keywords=("toolbox",)),
        ClassificationRule(
            object_type=ObjectType.PEDESTAL, keywords=("pedestal", "podium", "plinth")
        ),
        ClassificationRule(
            object_type=ObjectType.STAND,
            keywords=("stand", "holder", "hanger", "easel", "coatrack", "clothingrack"),
        ),
        # -- Plants (checked early: "pot" and "table" are common substrings of
        # "pottedplant"/"planttable"-style compounds, and the plant is the more
        # useful category for those) --------------------------------------
        ClassificationRule(
            object_type=ObjectType.PLANT,
            keywords=(
                "plant",
                "succulent",
                "fern",
                "cactus",
                "ficus",
                "orchid",
                "palm",
                "bamboo",
                "flower",
                "tree",
            ),
        ),
        # -- Kitchen / dining ------------------------------------------------
        ClassificationRule(
            object_type=ObjectType.CUTTING_BOARD,
            keywords=("cuttingboard", "cutting_board"),
        ),
        ClassificationRule(object_type=ObjectType.DISHWASHER, keywords=("dishwasher",)),
        ClassificationRule(
            object_type=ObjectType.REFRIGERATOR,
            keywords=("fridge", "refrigerator", "freezer"),
        ),
        ClassificationRule(object_type=ObjectType.SINK, keywords=("sink",)),
        ClassificationRule(object_type=ObjectType.OVEN, keywords=("oven", "stove")),
        ClassificationRule(object_type=ObjectType.MICROWAVE, keywords=("microwave",)),
        ClassificationRule(
            object_type=ObjectType.SMALL_APPLIANCE,
            keywords=("toaster", "coffeemaker", "kettle", "blender"),
        ),
        ClassificationRule(object_type=ObjectType.DISPENSER, keywords=("dispenser",)),
        ClassificationRule(
            object_type=ObjectType.CUTLERY,
            keywords=("cutlery", "fork", "spoon", "spatula", "rollingpin"),
        ),
        ClassificationRule(object_type=ObjectType.KNIFE, keywords=("knife",)),
        ClassificationRule(
            object_type=ObjectType.CUP, keywords=("cup", "mug", "tumbler", "teacup")
        ),
        ClassificationRule(
            object_type=ObjectType.GLASS, keywords=("glass", "wineglass")
        ),
        ClassificationRule(object_type=ObjectType.PLATE, keywords=("plate",)),
        ClassificationRule(object_type=ObjectType.BOWL, keywords=("bowl",)),
        ClassificationRule(object_type=ObjectType.BOTTLE, keywords=("bottle",)),
        ClassificationRule(
            object_type=ObjectType.JAR, keywords=("jar", "shaker", "spicejar")
        ),
        ClassificationRule(object_type=ObjectType.UTENSIL, keywords=("utensil",)),
        ClassificationRule(
            object_type=ObjectType.POT, keywords=("pot", "peppergrinder")
        ),
        ClassificationRule(object_type=ObjectType.TRAY, keywords=("tray",)),
        # -- Lighting --------------------------------------------------------
        ClassificationRule(object_type=ObjectType.CHANDELIER, keywords=("chandelier",)),
        ClassificationRule(object_type=ObjectType.NEON_SIGN, keywords=("neon",)),
        ClassificationRule(
            object_type=ObjectType.CANDLE,
            keywords=("candle", "candelabra", "candlestick", "lantern"),
        ),
        ClassificationRule(object_type=ObjectType.LAMP, keywords=("lamp",)),
        ClassificationRule(
            object_type=ObjectType.LIGHT_FIXTURE,
            keywords=(
                "light",
                "sconce",
                "fixture",
                "pendant",
                "ledstrip",
                "lightstrip",
            ),
        ),
        # -- Electronics (checked before decor/art: "printer" and
        # "smartphone" would otherwise match ART's "print"/"art" substrings)
        # ---------------------------------------------------------------
        ClassificationRule(
            object_type=ObjectType.TELEVISION, keywords=("tv", "television")
        ),
        ClassificationRule(object_type=ObjectType.PROJECTOR, keywords=("projector",)),
        ClassificationRule(
            object_type=ObjectType.COMPUTER, keywords=("computer", "laptop")
        ),
        ClassificationRule(object_type=ObjectType.KEYBOARD, keywords=("keyboard",)),
        ClassificationRule(object_type=ObjectType.MOUSE, keywords=("mouse",)),
        ClassificationRule(
            object_type=ObjectType.MONITOR, keywords=("monitor", "screen")
        ),
        ClassificationRule(object_type=ObjectType.CAMERA, keywords=("camera",)),
        ClassificationRule(object_type=ObjectType.SPEAKER, keywords=("speaker",)),
        ClassificationRule(
            object_type=ObjectType.PHONE, keywords=("phone", "smartphone")
        ),
        ClassificationRule(object_type=ObjectType.PRINTER, keywords=("printer",)),
        ClassificationRule(
            object_type=ObjectType.REMOTE_CONTROL, keywords=("remote", "controller")
        ),
        # -- Decor / art -------------------------------------------------------
        ClassificationRule(object_type=ObjectType.MIRROR, keywords=("mirror",)),
        ClassificationRule(object_type=ObjectType.CLOCK, keywords=("clock",)),
        ClassificationRule(
            object_type=ObjectType.SCULPTURE,
            keywords=("sculpture", "figurine", "statue", "bust", "mannequin"),
        ),
        ClassificationRule(
            object_type=ObjectType.VASE, keywords=("vase", "urn", "planter")
        ),
        ClassificationRule(
            object_type=ObjectType.TAPESTRY,
            keywords=("tapestry", "wallhanging", "banner", "flag"),
        ),
        ClassificationRule(
            object_type=ObjectType.FRAME, keywords=("frame", "pictureframe")
        ),
        ClassificationRule(object_type=ObjectType.PEGBOARD, keywords=("pegboard",)),
        ClassificationRule(
            object_type=ObjectType.SIGN,
            keywords=("sign", "menuboard", "whiteboard", "blackboard", "chart", "map"),
        ),
        ClassificationRule(
            object_type=ObjectType.ART,
            keywords=(
                "art",
                "painting",
                "poster",
                "print",
                "picture",
                "canvas",
                "mural",
                "decor",
                "ornament",
                "brassdecor",
                "stainedglass",
                "globe",
                "seashell",
            ),
        ),
        # -- Food --------------------------------------------------------------
        ClassificationRule(
            object_type=ObjectType.FOOD,
            keywords=(
                "apple",
                "fig",
                "pastry",
                "cannedgood",
                "canned",
                "condiment",
                "croissant",
                "bakingpowder",
                "flourbag",
                "bread",
                "herb",
                "spice",
            ),
        ),
        # -- Reading / office --------------------------------------------------
        ClassificationRule(
            object_type=ObjectType.BOOK,
            keywords=(
                "book",
                "notebook",
                "magazine",
                "notepad",
                "tome",
                "volume",
                "folio",
                "textbook",
                "cookbook",
                "hardcover",
                "novel",
                "codex",
            ),
        ),
        ClassificationRule(
            object_type=ObjectType.PEN, keywords=("pen", "pencil", "crayon", "quill")
        ),
        ClassificationRule(
            object_type=ObjectType.OFFICE_SUPPLY,
            keywords=(
                "stapler",
                "paperclip",
                "ruler",
                "folder",
                "eraser",
                "tape",
                "scissors",
                "businesscard",
            ),
        ),
        # -- Bath / personal care ----------------------------------------------
        ClassificationRule(object_type=ObjectType.TOILET, keywords=("toilet",)),
        ClassificationRule(
            object_type=ObjectType.BATHTUB, keywords=("bathtub", "shower")
        ),
        ClassificationRule(object_type=ObjectType.TOWEL, keywords=("towel", "napkin")),
        ClassificationRule(
            object_type=ObjectType.PERSONAL_CARE_PRODUCT,
            keywords=(
                "soap",
                "shampoo",
                "lotion",
                "conditioner",
                "toothbrush",
                "toothpaste",
                "cosmetic",
                "perfume",
                "sanitizer",
                "bodywash",
                "hairproduct",
                "comb",
                "brush",
                "diaper",
                "syringe",
                "medicalsupply",
                "stethoscope",
            ),
        ),
        # -- Tools / hardware ----------------------------------------------------
        ClassificationRule(
            object_type=ObjectType.TOOL,
            keywords=(
                "tool",
                "wrench",
                "hammer",
                "screwdriver",
                "drill",
                "pliers",
                "sander",
                "scale",
                "gauge",
            ),
        ),
        ClassificationRule(
            object_type=ObjectType.HARDWARE,
            keywords=(
                "gear",
                "wire",
                "pipe",
                "hook",
                "outlet",
                "cable",
                "circuit",
                "socket",
                "cog",
                "chip",
                "sensor",
                "router",
                "key",
                "button",
            ),
        ),
        ClassificationRule(object_type=ObjectType.LADDER, keywords=("ladder",)),
        ClassificationRule(
            object_type=ObjectType.SAFETY_EQUIPMENT,
            keywords=("extinguisher", "smokedetector", "firealarm"),
        ),
        # -- Containers ----------------------------------------------------------
        ClassificationRule(object_type=ObjectType.TRASH, keywords=("trash", "waste")),
        ClassificationRule(object_type=ObjectType.BASKET, keywords=("basket",)),
        ClassificationRule(object_type=ObjectType.BIN, keywords=("bin",)),
        ClassificationRule(object_type=ObjectType.BOX, keywords=("box",)),
        ClassificationRule(object_type=ObjectType.BUCKET, keywords=("bucket",)),
        ClassificationRule(
            object_type=ObjectType.CONTAINER,
            keywords=("container", "case", "can", "barrel", "tub", "trunk", "caddy"),
        ),
        # -- Structural / architectural --------------------------------------
        ClassificationRule(object_type=ObjectType.WINDOW, keywords=("window",)),
        ClassificationRule(object_type=ObjectType.DOOR, keywords=("door",)),
        ClassificationRule(object_type=ObjectType.FIREPLACE, keywords=("fireplace",)),
        ClassificationRule(object_type=ObjectType.VENT, keywords=("vent", "radiator")),
        ClassificationRule(
            object_type=ObjectType.PANEL,
            keywords=(
                "panel",
                "tile",
                "wallpaper",
                "molding",
                "column",
                "beam",
                "arch",
                "grille",
                "trim",
            ),
        ),
        # -- Textiles --------------------------------------------------------
        ClassificationRule(
            object_type=ObjectType.PILLOW, keywords=("pillow", "cushion")
        ),
        ClassificationRule(
            object_type=ObjectType.TEXTILE,
            keywords=("textile", "fabric", "rug", "carpet", "blanket"),
        ),
        # -- Misc ---------------------------------------------------------------
        ClassificationRule(
            object_type=ObjectType.APPAREL, keywords=("shoe", "watch", "glasses")
        ),
        ClassificationRule(
            object_type=ObjectType.SPORTS_EQUIPMENT,
            keywords=("dumbbell", "treadmill", "elliptical", "kettlebell"),
        ),
        ClassificationRule(
            object_type=ObjectType.VEHICLE, keywords=("car", "bike", "tire")
        ),
        ClassificationRule(
            object_type=ObjectType.RETAIL_FIXTURE,
            keywords=(
                "cashregister",
                "register",
                "checkout",
                "pricetag",
                "coin",
                "display",
                "kiosk",
                "station",
                "booth",
            ),
        ),
        ClassificationRule(object_type=ObjectType.TOY, keywords=("toy",)),
        ClassificationRule(
            object_type=ObjectType.WASHING_MACHINE,
            keywords=("washingmachine", "washer"),
        ),
        ClassificationRule(object_type=ObjectType.DRYER, keywords=("dryer",)),
    )
    """
    The rules tested in order against a raw type string; the first rule with a matching
    keyword decides the category.
    """

    def classify(self, *, raw_type: str) -> ObjectType:
        """
        Return the :class:`ObjectType` category whose keywords best match *raw_type*.

        :param raw_type: A raw, near-instance-specific ``object_type`` string from the
            sage10k dataset (e.g. ``"book2"``).
        :return: The best-matching generalized category, or :attr:`ObjectType.OTHER` if
            no keyword matches.
        """
        normalized = raw_type.strip().lower()
        for rule in self.rules:
            if any(keyword in normalized for keyword in rule.keywords):
                return rule.object_type
        return ObjectType.OTHER


# %% shelf membership classification
@dataclass(frozen=True, kw_only=True)
class ShelfMembershipClassifier:
    """
    Decides whether a free-form furniture name from the raw sage10k dataset (e.g.
    ``"bookshelf2"``, ``"storagecabinet"``) describes shelf-like storage furniture at
    all.

    Matching is a case-insensitive substring lookup against :attr:`keywords`. This
    is the gate deciding which furniture enters training as a shelf -- a name outside
    the keyword set answers ``False`` rather than being admitted as some catch-all
    kind of shelf, which would let every table and chair in the dataset in.

    A shelf's kind is no longer classified from its furniture name; see
    :attr:`~experiments.shelf_generation_experiments.shelf_schema.RelationalCircuitExperimentShelf.theme_dominant_type`,
    which is derived from what is actually placed on the shelf instead.
    """

    keywords: tuple[str, ...] = (
        "bookshelf",
        "bookcase",
        "book_shelf",
        "book_case",
        "cabinet",
        "sideboard",
        "console",
        "credenza",
        "shelf",
        "shelv",
        "rack",
    )
    """
    Keywords identifying shelf-like furniture, matched as substrings of the raw name.
    """

    def is_shelf_like(self, *, raw_type: str) -> bool:
        """
        Decide whether a raw furniture name describes shelf-like storage furniture.

        :param raw_type: The dataset's free-form name for the furniture.
        :return:``True`` when the name matches a modelled shelf-like keyword.
        """
        normalized_type = raw_type.lower()
        return any(keyword in normalized_type for keyword in self.keywords)
