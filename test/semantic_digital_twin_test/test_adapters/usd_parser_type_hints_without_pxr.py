"""
Resolves the type hints of every class of the USD parser in a Python process that cannot
import usd-core, as a process generating the ORM interfaces without it does.
"""

from __future__ import annotations

import importlib
import inspect
import sys

import typing_extensions

# %% type hints without pxr


def resolve_usd_parser_type_hints_without_pxr() -> None:
    """
    Blocks the import of pxr, imports the USD parser and resolves the type hints of each
    class it defines; raises if one does not resolve.
    """
    sys.modules["pxr"] = None
    parser = importlib.import_module("semantic_digital_twin.adapters.usd.parser")
    for _, parser_class in inspect.getmembers(parser, inspect.isclass):
        if parser_class.__module__ == parser.__name__:
            typing_extensions.get_type_hints(parser_class)


if __name__ == "__main__":
    resolve_usd_parser_type_hints_without_pxr()
