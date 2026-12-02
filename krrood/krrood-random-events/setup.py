"""
Builds krrood-random-events with its C++ extension, compiled by pybind11.
"""

from __future__ import annotations

import sys

from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

ext_modules = [
    Pybind11Extension(
        "krrood.random_events.random_events_lib",
        [
            "src/random_events_lib/export/bindings.cpp",
            "src/random_events_lib/random_events_lib/src/sigma_algebra.cpp",
            "src/random_events_lib/random_events_lib/src/set.cpp",
            "src/random_events_lib/random_events_lib/src/product_algebra.cpp",
        ],  # C++ binding source
        include_dirs=[
            "src/random_events_lib/random_events_lib/include"
        ],  # Include directory for C++ headers
        cxx_std=17,
        # MSVC accepts the operator words `and`, `or` and `not` only in conformance mode.
        extra_compile_args=["/permissive-"] if sys.platform == "win32" else [],
    ),
]


setup(
    ext_modules=ext_modules,
    cmdclass={"build_ext": build_ext},
)
