"""
Builds krrood-probabilistic-models with the impurity of joint probability trees,
compiled by Cython.
"""

from __future__ import annotations

import numpy
from Cython.Build import cythonize
from setuptools import Extension, setup

# %% extensions

extensions = [
    Extension(
        "krrood.probabilistic_models.learning.structure.jpt.impurity",
        ["src/krrood/probabilistic_models/learning/structure/jpt/impurity.pyx"],
        include_dirs=[numpy.get_include()],
        language="c++",
    ),
]

# %% setup

setup(ext_modules=cythonize(extensions))
