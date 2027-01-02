"""
Symbolic math utilities built on top of CasADi.

This module provides small, object oriented wrappers around symbolic arrays
and functions. It aims to make operations on scalars, vectors and matrices
feel similar to NumPy, while keeping expressions symbolic so they can be
compiled and evaluated efficiently.

The public API centers around the following types:

- Scalar: symbolic scalar values
- Vector: symbolic equivalent to numpy 1d arrays
- Matrix: symbolic matrices of arbitrary 2d shape

There are helpers to create variables, to compile expressions for fast
numerical evaluation, and to perform common operations such as stacking,
logical composition, and conditional selection.
"""

from __future__ import annotations

import builtins
import copy
import inspect
import math
import operator
import sys
import threading
import weakref
from types import TracebackType
from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import field, dataclass
from enum import IntEnum, StrEnum
from functools import partial, wraps
from inspect import BoundArguments
from uuid import UUID, uuid4

import casadi as ca
import numpy as np
from scipy import sparse as sp
from typing_extensions import ClassVar, Iterable, Sequence, Self, Callable, TypeVar, Any

from krrood.adapters.deserialized_object_tracker import DeserializedObjectTracker
from krrood.adapters.json_serializer import SubclassJSONSerializer, from_json, to_json
from krrood.patterns.field_metadata import JSONMetadata
from krrood.symbolic_math.exceptions import (
    HasFreeVariablesError,
    DuplicateVariablesError,
    WrongNumberOfArgsError,
    NotSquareMatrixError,
    NotScalerError,
    NotColumnVectorError,
    NotEnoughArgumentsError,
    MathematicalOperation,
    UnsupportedOperationError,
    WrongDimensionsError,
    CannotConvertToStringError,
    UnhashableExpressionError,
)

EPS: float = sys.float_info.epsilon * 4.0


class CasadiLock:
    """
    Serialises every construction and copy of a CasADi expression.

    CasADi reference-counts the nodes its expressions share without atomics, so two
    threads building or copying expressions that reach the same node corrupt those
    counts and crash the process natively. Every code path that creates or copies an
    expression from more than one thread must hold this lock.

    .. note::
        Take it innermost. A memoized call already copies its cached expression under
        this lock, so acquiring a memoization lock while holding this one would order
        the two locks both ways round.
    """

    _lock: ClassVar[threading.RLock] = threading.RLock()
    """
    The single lock every CasADi expression is built and copied under.

    Reentrant because building an expression composes other expressions, and copying one
    copies the expressions it contains.
    """

    def __enter__(self) -> CasadiLock:
        """
        Waits until no other thread is inside CasADi.
        """
        self._lock.acquire()
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """
        Lets the next thread into CasADi.
        """
        self._lock.release()


@dataclass(kw_only=True)
class VariableGroup:
    """
    A homogeneous, ordered group of variables that forms one input block.
    """

    variables: tuple[FloatVariable, ...]

    def __len__(self) -> int:
        return len(self.variables)


@dataclass(kw_only=True)
class VariableParameters:
    """
    A collection of variable groups that define the input blocks of a compiled function.
    """

    groups: tuple[VariableGroup, ...]

    def __len__(self) -> int:
        return len(self.groups)

    def flatten(self) -> tuple[FloatVariable, ...]:
        return tuple(v for g in self.groups for v in g.variables)

    @classmethod
    def from_lists(cls, *args: list[FloatVariable]) -> VariableParameters:
        """
        Creates a new instance of VariableParameters from multiple lists.

        :param args: A variable number of lists, where each list contains FloatVariable
            instances.
        :return: A new instance of VariableParameters created from the provided lists.
        """
        return cls(groups=tuple(VariableGroup(variables=tuple(g)) for g in args))

    def to_casadi_parameters(self) -> list[ca.SX]:
        casadi_parameters = []
        if len(self) > 0:
            # create an array for each VariableGroup
            casadi_parameters = [to_sx(list(group.variables)) for group in self.groups]
        return casadi_parameters


@dataclass(kw_only=True)
class _Layout(ABC):
    """
    Represents an abstract base class for layout handling and compilation.
    """

    compiled: CompiledFunction
    """
    Reference to the CompiledFunction that is being compiled.
    """

    def is_empty_result(self) -> bool:
        return len(self.compiled.expression) == 0

    @abstractmethod
    def compile(self, *, casadi_parameters: list[ca.SX]) -> None: ...

    def _create_casadi_function(self, *, casadi_parameters: list[ca.SX]) -> None:
        """
        Create the function that evaluates the expression, and its buffer.

        :param casadi_parameters: The parameters of the function.
        """
        self.compiled._compiled_casadi_function = ca.Function(
            "f", casadi_parameters, [self.compiled.expression.casadi_sx]
        )
        self.compiled._function_buffer, self.compiled._function_evaluator = (
            self.compiled._compiled_casadi_function.buffer()
        )

    @abstractmethod
    def setup_output(self) -> None: ...


@dataclass(kw_only=True)
class _DenseLayout(_Layout):
    """
    Strategy for dense compiled function setup.
    """

    def compile(self, *, casadi_parameters: list[ca.SX]) -> None:
        self.compiled.expression.casadi_sx = ca.densify(
            self.compiled.expression.casadi_sx
        )
        self._create_casadi_function(casadi_parameters=casadi_parameters)

    def setup_output(self) -> None:
        expr = self.compiled.expression
        if expr.shape[1] <= 1:
            shape = expr.shape[0]
        else:
            shape = expr.shape
        self.compiled._out = np.zeros(shape, order="F")
        self.compiled._function_buffer.set_res(0, memoryview(self.compiled._out))


@dataclass(kw_only=True)
class _SparseLayout(_Layout):
    """
    Strategy for sparse compiled function setup.
    """

    def compile(self, *, casadi_parameters: list[ca.SX]) -> None:
        self.compiled.expression.casadi_sx = ca.sparsify(
            self.compiled.expression.casadi_sx
        )
        self._create_casadi_function(casadi_parameters=casadi_parameters)
        self.csc_indices, self.csc_indptr = (
            self.compiled.expression.casadi_sx.sparsity().get_ccs()
        )
        self.zeroes = np.zeros(self.compiled.expression.casadi_sx.nnz())

    def setup_output(self) -> None:
        expr = self.compiled.expression
        out = sp.csc_matrix(
            arg1=(
                self.zeroes,
                self.csc_indptr,
                self.csc_indices,
            ),
            shape=expr.shape,
        )
        self.compiled._out = out
        self.compiled._function_buffer.set_res(0, memoryview(out.data))


@dataclass(kw_only=True)
class CompiledFunction:
    """
    A compiled symbolic function that can be efficiently evaluated with CasADi.

    This class compiles symbolic expressions into optimized CasADi functions that can be
    evaluated efficiently. It supports both sparse and dense matrices and handles
    parameter substitution automatically.
    """

    expression: SymbolicMathType
    """
    The symbolic expression to compile.
    """

    variable_parameters: VariableParameters | None = None
    """
    The input parameters for the compiled symbolic expression.
    """

    sparse: bool = False
    """
    Whether to return a sparse matrix or a dense numpy matrix.
    """

    _layout: _Layout = field(init=False, repr=False)
    """
    The layout strategy to use for the compiled function.
    """

    _compiled_casadi_function: ca.Function = field(init=False, repr=False)

    _function_buffer: ca.FunctionBuffer = field(init=False, repr=False)
    _function_evaluator: partial = field(init=False, repr=False)
    """
    Helpers to avoid new memory allocation during function evaluation.
    """

    _out: np.ndarray | sp.csc_matrix = field(init=False)
    """
    The result of a function evaluation is stored in this variable.
    """

    _is_constant: bool = False
    """
    Used to memorize if the result must be recomputed every time.
    """

    _call_lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False
    )
    """
    Serialises :meth:`__call__` so binding every positional argument into, and
    evaluating from, the shared ``_function_buffer``/``_out`` buffers is atomic to
    concurrent callers.

    Does not guard :meth:`bind_args_to_memory_view` or :meth:`evaluate` when called
    directly: production call sites bind once during setup and then call ``evaluate()``
    alone on every control-loop tick from a single owning thread, and that path stays
    lock-free to avoid adding synchronization cost to a real-time loop.
    """

    def __post_init__(self):
        # Normalize variable_parameters to VariableParameters
        if self.variable_parameters is None:
            free_vars = self.expression.free_variables()
            if len(free_vars) == 0:
                vp = VariableParameters(groups=tuple())
            else:
                vp = VariableParameters(
                    groups=(VariableGroup(variables=tuple(free_vars)),)
                )
            self.variable_parameters = vp

        # Validate variables
        self._validate_variables()

        if len(self.expression) == 0:
            self._setup_empty_result()
            return

        self._setup_compiled_function()
        self._layout.setup_output()
        if len(self.variable_parameters.flatten()) == 0:
            self._setup_constant_result()

    def _validate_variables(self):
        """
        Validates variables for both missing and duplicate issues.
        """
        variables = list(self.variable_parameters.flatten())
        variables_set = set(variables)

        # Check for missing variables
        missing_variables = set(self.expression.free_variables()).difference(
            variables_set
        )
        if missing_variables:
            raise HasFreeVariablesError(variables=list(missing_variables))

        # Check for duplicate variables
        if len(variables_set) != len(variables):
            variable_counts = Counter(variables)
            all_duplicates = [
                variable
                for variable, count in variable_counts.items()
                if count > 1
                for _ in range(count)
            ]
            raise DuplicateVariablesError(variables=all_duplicates)

    def _setup_empty_result(self) -> None:
        """
        Setup result for empty expressions.
        """
        if self.sparse:
            self._out = sp.csc_matrix(np.empty(self.expression.shape))
        else:
            self._out = np.empty(self.expression.shape)
        self._is_constant = True

    def is_result_empty(self) -> bool:
        return self._out.size == 0

    def _setup_compiled_function(self) -> None:
        """
        Setup the CasADi compiled function.
        """
        self._layout = (
            _SparseLayout(compiled=self) if self.sparse else _DenseLayout(compiled=self)
        )
        self._layout.compile(
            casadi_parameters=self.variable_parameters.to_casadi_parameters()
        )

    def _setup_constant_result(self) -> None:
        """
        Setup result for constant expressions (no parameters).

        For expressions with no free parameters, we can evaluate once and return the
        constant result for all future calls.
        """
        self._function_evaluator()
        self._is_constant = True

    def bind_args_to_memory_view(
        self, *, arg_idx: int, numpy_array: np.ndarray
    ) -> None:
        """
        Binds the arg at index arg_idx to the memoryview of a numpy_array.

        If your args keep the same memory across calls, you only need to bind them once.

        .. warning:: Not synchronized with :meth:`evaluate` or :meth:`__call__`. Calling
            this directly from multiple threads on the same instance, concurrently with
            an :meth:`evaluate` call, is not protected by :attr:`_call_lock`.
        """
        if not self._is_constant:
            self._function_buffer.set_arg(arg_idx, memoryview(numpy_array))

    def evaluate(self) -> np.ndarray | sp.csc_matrix:
        """
        Evaluate the compiled function with the current args.

        .. warning:: Not synchronized with :meth:`bind_args_to_memory_view` or
            :meth:`__call__`. Calling this directly from multiple threads on the same
            instance is not protected by :attr:`_call_lock`; the intended usage is one
            owning thread binding once and then calling this repeatedly.
        """
        if not self._is_constant:
            self._function_evaluator()
        return self._out

    def __call__(self, *args: np.ndarray) -> np.ndarray | sp.csc_matrix:
        """
        Efficiently evaluate the compiled function with positional arguments by directly
        writing the memory of the numpy arrays to the memoryview of the compiled
        function. Similarly, the result will be written to the output buffer and does
        not allocate new memory on each eval.

        Safe to call concurrently from multiple threads on the same instance:
        :attr:`_call_lock` serialises the bind-then-evaluate sequence so one caller
        cannot observe another caller's in-flight arguments or result.

        :param args: A numpy array for each VariableGroup in self.variable_parameters.
            .. warning:: Make sure the numpy array is of type float! (check is too expensive)
        :return: The evaluated result as numpy array or sparse matrix
        """
        with self._call_lock:
            if self._is_constant:
                return self._out
            expected_number_of_args = len(self.variable_parameters)
            actual_number_of_args = len(args)
            if expected_number_of_args != actual_number_of_args:
                raise WrongNumberOfArgsError(
                    expected_number_of_args=expected_number_of_args,
                    actual_number_of_args=actual_number_of_args,
                )
            for arg_idx, arg in enumerate(args):
                self.bind_args_to_memory_view(arg_idx=arg_idx, numpy_array=arg)
            return self.evaluate()

    def call_with_kwargs(self, **kwargs: float) -> np.ndarray:
        """
        Call the object instance with the provided keyword arguments.

        This method retrieves the required arguments from the keyword arguments based on the defined
        `variable_parameters`, compiles them into an array, and then calls the instance
        with the constructed array.

        :param kwargs: A dictionary of keyword arguments containing the parameters
            that match the variables defined in `variable_parameters`.
        :return: A NumPy array resulting from invoking the callable object instance
            with the filtered arguments.
        """
        args = []
        for group in self.variable_parameters.groups:
            for param in group.variables:
                args.append(kwargs[str(param)])
        filtered_args = np.array(args, dtype=float)
        return self(filtered_args)


@dataclass(kw_only=True)
class CompiledFunctionWithViews:
    """
    A wrapper for CompiledFunction which automatically splits the result array into
    multiple views, with minimal overhead.

    Useful, when many arrays must be evaluated at the same time, especially when they
    depend on the same variables. __call__ returns first a list of expressions, followed
    by additional_views. e.g. CompiledFunctionWithViews(expressions=[expr1, expr2],
    additional_views=[(start, end)])     returns [expr1_result, expr2_result,
    np.concatenate([expr1_result, expr2_result])[start:end]]
    """

    expressions: list[SymbolicMathType]
    """
    The list of expressions to be compiled.
    """

    parameters: VariableParameters
    """
    The input parameters for the compiled symbolic expression.
    """

    additional_views: list[slice] | None = field(default_factory=list)
    """
    If additional views are required that don't correspond to the expressions directly.
    """

    compiled_function: CompiledFunction = field(init=False)
    """
    Reference to the compiled function.
    """

    split_out_view: list[np.ndarray] = field(init=False)
    """
    Views to the out buffer of the compiled function.
    """

    def __post_init__(self):
        combined_expression = Matrix.vstack(list_of_matrices=self.expressions)
        self.compiled_function = combined_expression.compile(
            parameters=self.parameters, sparse=False
        )
        slices = []
        start = 0
        for expression in self.expressions[:-1]:
            end = start + expression.shape[0]
            slices.append(end)
            start = end
        self.split_out_view = np.split(self.compiled_function._out, slices)
        for expression_slice in self.additional_views:
            self.split_out_view.append(self.compiled_function._out[expression_slice])

    def __call__(self, *args: np.ndarray) -> list[np.ndarray]:
        """
        :param args: A numpy array for each List[FloatVariable] in self.variable_parameters.
        :return: A np array for each expression, followed by arrays corresponding to the additional views.
            They are all views on self.compiled_function.out.
        """
        self.compiled_function(*args)
        return self.split_out_view


@dataclass(kw_only=True, eq=False, repr=False)
class SymbolicMathType(ABC):
    """
    A wrapper around CasADi's ca.SX, with better usability.
    """

    _casadi_sx: ca.SX = field(kw_only=True, default_factory=ca.SX, repr=False)
    """
    Reference to the casadi data structure of type casadi.SX.
    """

    pinned_free_variables: list[FloatVariable] = field(
        kw_only=True,
        repr=False,
        default_factory=list,
        metadata=JSONMetadata(serialize=False).as_dict(),
    )
    """
    Strong references to this expression's free variables, keeping them alive.

    :attr:`FloatVariable._registry` holds its variables weakly, so an expression whose
    variables are referenced nowhere else can no longer report them. Empty means this
    expression pins nothing, which is the case for every expression built by
    :meth:`from_casadi_sx` and therefore for every result of an arithmetic operation.
    """

    def __post_init__(self):
        # constants have no free variables, so skip the casadi graph scan for them.
        self.pinned_free_variables = [] if self.is_constant() else self.free_variables()

    @classmethod
    def from_casadi_sx(cls, *, casadi_sx: ca.SX) -> Self:
        result = cls.__new__(cls)
        # result = cls() is equivalent but slightly slower. if anything is sus with symbolic math, try if this fixes it
        result.casadi_sx = casadi_sx
        result.pinned_free_variables = []
        return result

    @property
    def casadi_sx(self) -> ca.SX:
        return self._casadi_sx

    @casadi_sx.setter
    def casadi_sx(self, casadi_sx: ca.SX) -> None:
        self._casadi_sx = casadi_sx
        self._verify_type()

    @abstractmethod
    def _verify_type(self):
        """
        Called after the casadi_sx is set.

        Checks that the casadi_sx has the correct properties for this subclass.
        """

    def __str__(self):
        return str(self.casadi_sx)

    def __hash__(self) -> int:
        """
        :return: The hash of the casadi expression.
        :raises UnhashableExpressionError: If the expression is not a scalar.
        """
        if not self.is_scalar():
            raise UnhashableExpressionError(expression=self)
        return hash(self.casadi_sx)

    def pretty_str(self) -> list[list[str]]:
        """
        Turns a symbolic type into a more or less readable string.
        """
        result_list = np.zeros(self.shape).tolist()
        for x_index in range(self.shape[0]):
            for y_index in range(self.shape[1]):
                s = str(self[x_index, y_index])
                parts = s.split(", ")
                result = parts[-1]
                for x in reversed(parts[:-1]):
                    equal_position = len(x.split("=")[0])
                    index = x[:equal_position]
                    sub = x[equal_position + 1 :]
                    result = result.replace(index, sub)
                result_list[x_index][y_index] = result
        return result_list

    def is_scalar(self) -> bool:
        return self._casadi_sx.is_scalar()

    def __array__(self):
        return self.to_np()

    def __repr__(self):
        return f"{self.__class__.__name__}({repr(self.casadi_sx)[3:-1]})"

    def __getitem__(
        self, item: np.ndarray | int | slice | tuple[int | slice, int | slice]
    ) -> Scalar | Vector:
        """
        Gives this class the getitem behavior of numpy.
        """
        if isinstance(item, np.ndarray) and item.dtype == bool:
            item = (np.where(item)[0], slice(None, None))
        item_sx = self.casadi_sx[item]
        if item_sx.shape == (1, 1):
            return Scalar.from_casadi_sx(casadi_sx=item_sx)
        if item_sx.shape[0] == 1 or item_sx.shape[1] == 1:
            return Vector.from_casadi_sx(casadi_sx=item_sx)
        return Matrix.from_casadi_sx(casadi_sx=item_sx)

    def __setitem__(
        self,
        key: int | slice | tuple[int | slice, int | slice],
        value: ScalarData | VectorData | MatrixData,
    ):
        """
        Gives this class the setitem behavior of numpy.
        """
        self.casadi_sx[key] = value.casadi_sx if hasattr(value, "casadi_sx") else value

    @property
    def shape(self) -> tuple[int, int]:
        return self.casadi_sx.shape

    def flatten(self) -> Vector:
        """
        Returns a row-major flattened Vector, matching
        `numpy.ndarray.flatten(order='C')`.
        """
        rows, cols = self.shape
        if rows == 0 or cols == 0:
            return Vector([])
        flat = ca.reshape(self.casadi_sx.T, rows * cols, 1)
        return Vector.from_casadi_sx(casadi_sx=flat)

    def __len__(self) -> int:
        return self.shape[0]

    def free_variables(self) -> list[FloatVariable]:
        return [
            FloatVariable._registry[symbol.element_hash()]
            for symbol in ca.symvar(self.casadi_sx)
        ]

    def is_constant(self) -> bool:
        return self.casadi_sx.is_constant()

    def to_np(self) -> np.ndarray:
        """
        Transforms the data into a numpy array.

        Only works if the expression has no free variables.

        ..note::
            This does not need to be called to do numpy operations on the expression.
            One can just pass the expression directly
        """
        if not self.is_constant():
            raise HasFreeVariablesError(variables=self.free_variables())

        dm = ca.DM(self.casadi_sx)
        out = dm.full()  # numpy.ndarray (2-D)

        if out.shape[0] == 1 or out.shape[1] == 1:
            # CasADi uses column-major internally; preserve that on flatten
            return out.ravel(order="F")

        return out

    def to_list(self) -> list:
        """
        Converts the symbolic expression into a nested Python list, like numpy.tolist.

        The expression must be constant; otherwise a HasFreeVariablesError is raised.
        """
        return self.to_np().tolist()

    def safe_division(
        self,
        *,
        other: GenericSymbolicType,
        if_nan: ScalarData | None = None,
    ) -> GenericSymbolicType:
        """
        A version of division where no sub-expression is ever NaN.

        The expression would evaluate to 'if_nan', but you should probably never work
        with the 'if_nan' result. However, if one sub-expressions is NaN, the whole
        expression evaluates to NaN, even if it is only in a branch of an if-else, that
        is not returned. This method is a workaround for such cases.
        """
        if if_nan is None:
            if_nan = 0
        save_denominator = if_eq_zero(
            condition=other, if_result=Scalar(data=1), else_result=other
        )
        return if_eq_zero(other, if_result=if_nan, else_result=self / save_denominator)

    def compile(
        self,
        *,
        parameters: VariableParameters | None = None,
        sparse: bool = False,
    ) -> CompiledFunction:
        """
        Compiles the function into a representation that can be executed efficiently.

        This method allows for optional parameterization and the ability to specify
        whether the compilation should consider a sparse representation.

        :param parameters: A list of parameter sets, where each set contains variables
            that define the configuration for the compiled function. If set to None, no
            parameters are applied.
        :param sparse: A boolean that determines whether the compiled function should
            use a sparse representation. Defaults to False.
        :return: The compiled function as an instance of CompiledFunction.
        """
        return CompiledFunction(
            expression=self, variable_parameters=parameters, sparse=sparse
        )

    def evaluate(self) -> np.ndarray:
        """
        Substitutes the free variables in this expression using their `resolve` method
        and compute the result.

        :return: The evaluated value of this expression.
        """
        f = self.compile(
            parameters=VariableParameters.from_lists(self.free_variables()),
            sparse=False,
        )
        return f(
            np.array([s.resolve() for s in self.free_variables()], dtype=np.float64)
        )

    def substitute(
        self,
        *,
        old_variables: list[FloatVariable],
        new_variables: list[ScalarData] | Vector,
    ) -> Self:
        """
        Replace variables in an expression with new variables or expressions.

        This function substitutes variables in the given expression with the provided
        new variables or expressions. It ensures that the original expression remains
        unaltered and creates a new instance with the substitutions applied.

        :param old_variables: A list of variables in the expression which need to be
            replaced.
        :param new_variables: A list of new variables or expressions which will replace
            the old variables. The length of this list must correspond to the
            `old_variables` list.
        :return: A new expression with the specified variables replaced.
        """
        old_variables = to_sx(old_variables)
        new_variables = ca.densify(to_sx(new_variables))
        result = copy.copy(self)
        result.casadi_sx = ca.substitute(result.casadi_sx, old_variables, new_variables)
        return result

    def equivalent(self, *, other: ScalarData) -> bool:
        """
        Determines whether two scalar expressions are mathematically equivalent by
        simplifying and comparing them.

        :param other: Second scalar expression to compare
        :return: True if the two expressions are equivalent, otherwise False
        """
        other_expression = to_sx(other)
        return ca.is_equal(
            ca.simplify(self.casadi_sx), ca.simplify(other_expression), 5
        )

    def __copy__(self) -> Self:
        """
        :return: A copy of this expression holding a copy of its CasADi data and
            sharing every other attribute, such as the frames of a spatial type.
        """
        result = type(self).__new__(type(self))
        result.__dict__.update(self.__dict__)
        result._casadi_sx = copy.copy(self.casadi_sx)
        return result

    def __neg__(self) -> Self:
        return self.from_casadi_sx(casadi_sx=ca.SX.unary(ca.OP_NEG, self.casadi_sx))

    def __abs__(self) -> Self:
        return self.from_casadi_sx(casadi_sx=ca.SX.unary(ca.OP_FABS, self.casadi_sx))

    def jacobian(self, *, variables: Iterable[FloatVariable]) -> Matrix:
        """
        Compute the Jacobian matrix of a vector of expressions with respect to a vector
        of variables.

        This function calculates the Jacobian matrix, which is a matrix of all first-
        order partial derivatives of a vector of functions with respect to a vector of
        variables.

        :param variables: The variables with respect to which the partial derivatives
            are taken.
        :return: The Jacobian matrix as an SymbolicMathType.
        """
        return Matrix.from_casadi_sx(
            casadi_sx=ca.jacobian(self.casadi_sx, to_sx(variables))
        )

    def jacobian_dot(
        self,
        *,
        variables: Iterable[FloatVariable],
        variables_dot: Iterable[FloatVariable],
    ) -> Matrix:
        """
        Compute the total derivative of the Jacobian matrix.

        This function calculates the time derivative of a Jacobian matrix given a set of
        expressions and variables, along with their corresponding derivatives. For each
        element in the Jacobian matrix, this method computes the total derivative based
        on the provided variables and their time derivatives.

        :param variables: Iterable containing the variables with respect to which the
            Jacobian is calculated.
        :param variables_dot: Iterable containing the time derivatives of the
            corresponding variables in `variables`.
        :return: The time derivative of the Jacobian matrix.
        """
        Jd = self.jacobian(variables=variables)
        for i in range(Jd.shape[0]):
            for j in range(Jd.shape[1]):
                Jd[i, j] = Jd[i, j].total_derivative(
                    variables=variables, variables_dot=variables_dot
                )
        return Jd

    def jacobian_ddot(
        self,
        *,
        variables: Iterable[FloatVariable],
        variables_dot: Iterable[FloatVariable],
        variables_ddot: Iterable[FloatVariable],
    ) -> Matrix:
        """
        Compute the second-order total derivative of the Jacobian matrix.

        This function computes the Jacobian matrix of the given expressions with respect
        to specified variables and further calculates the second-order total derivative
        for each element in the Jacobian matrix with respect to the provided variables,
        their first-order derivatives, and their second-order derivatives.

        :param variables: An iterable of symbolic variables representing the primary
            variables with respect to which the Jacobian and derivatives are calculated.
        :param variables_dot: An iterable of symbolic variables representing the first-
            order derivatives of the primary variables.
        :param variables_ddot: An iterable of symbolic variables representing the
            second-order derivatives of the primary variables.
        :return: A symbolic matrix representing the second-order total derivative of the
            Jacobian matrix of the provided expressions.
        """
        Jdd = self.jacobian(variables=variables)
        for i in range(Jdd.shape[0]):
            for j in range(Jdd.shape[1]):
                Jdd[i, j] = Jdd[i, j].second_order_total_derivative(
                    variables=variables,
                    variables_dot=variables_dot,
                    variables_ddot=variables_ddot,
                )
        return Jdd

    def total_derivative(
        self,
        *,
        variables: Iterable[FloatVariable],
        variables_dot: Iterable[FloatVariable],
    ) -> Vector:
        """
        Compute the total derivative of an expression with respect to given variables
        and their derivatives (dot variables).

        The total derivative accounts for a dependent relationship where the specified
        variables represent the variables of interest, and the dot variables represent
        the time derivatives of those variables.

        :param variables: Iterable of variables with respect to which the derivative is
            computed.
        :param variables_dot: Iterable of dot variables representing the derivatives of
            the variables.
        :return: The expression resulting from the total derivative computation.
        """
        return Vector.from_casadi_sx(
            casadi_sx=ca.jtimes(self.casadi_sx, to_sx(variables), to_sx(variables_dot))
        )

    def second_order_total_derivative(
        self,
        *,
        variables: Iterable[FloatVariable],
        variables_dot: Iterable[FloatVariable],
        variables_ddot: Iterable[FloatVariable],
    ) -> Vector:
        """
        Computes the second-order total derivative of an expression with respect to a
        set of variables.

        This function takes an expression and computes its second-order total derivative
        using provided variables, their first-order derivatives, and their second-order
        derivatives. The computation internally constructs a Hessian matrix of the
        expression and multiplies it by a vector that combines the provided derivative
        data.

        :param variables: Iterable containing the variables with respect to which the
            derivative is calculated.
        :param variables_dot: Iterable containing the first-order derivatives of the
            variables.
        :param variables_ddot: Iterable containing the second-order derivatives of the
            variables.
        :return: The computed second-order total derivative, returned as an
            `SymbolicMathType`.
        """
        variables = to_sx(variables)
        variables_dot = to_sx(variables_dot)
        variables_ddot = to_sx(variables_ddot)
        v = []
        for i in range(variables.shape[0]):
            for j in range(variables.shape[0]):
                if i == j:
                    v.append(variables_ddot[i])
                else:
                    v.append(variables_dot[i] * variables_dot[j])
        v = Vector(v)
        H = Matrix(ca.hessian(to_sx(self), variables)[0])
        H = H.reshape(new_shape=(1, len(H) ** 2))
        return H.dot(other=v)


# %% JSON serialization


class SymbolicMathJSONKey(StrEnum):
    """
    The keys of the JSON a symbolic math value is serialized to.
    """

    VALUES = "values"
    """
    The entries of a constant value, as a list of rows.
    """

    EXPRESSION = "expression"
    """
    The :class:`ExpressionGraph` of a value that depends on variables.
    """

    FREE_VARIABLES = "free_variables"
    """
    The variables an expression graph is computed from.
    """

    CASADI_FUNCTION = "casadi_function"
    """
    The serialized CasADi function an expression graph computes its value with.
    """

    ID = "id"
    """
    The id of a float variable.
    """

    NAME = "name"
    """
    The name of a float variable.
    """


@dataclass(kw_only=True, eq=False, repr=False)
class SerializableSymbolicMathType(SymbolicMathType, SubclassJSONSerializer):
    """
    A symbolic math value that can be serialized to JSON.

    A constant is serialized as its entries, a value that depends on variables as the
    :class:`ExpressionGraph` computing it.
    """

    def to_json(self, **kwargs) -> dict[str, Any]:
        result = super().to_json(**kwargs)
        result.update(self._value_to_json(**kwargs))
        return result

    def _value_to_json(self, **kwargs) -> dict[str, Any]:
        """
        :param kwargs: Keyword arguments to hand on to nested ``to_json`` calls.
        :return: The JSON entries describing the value itself.
        """
        if self.is_constant():
            return {SymbolicMathJSONKey.VALUES: ca.DM(self.casadi_sx).full().tolist()}
        return {
            SymbolicMathJSONKey.EXPRESSION: ExpressionGraph.from_expression(
                expression=self
            ).to_json(**kwargs)
        }

    @classmethod
    def _from_json(cls, *, data: dict[str, Any], **kwargs) -> Self:
        if SymbolicMathJSONKey.EXPRESSION in data:
            return ExpressionGraph.from_json(
                data=data[SymbolicMathJSONKey.EXPRESSION], **kwargs
            ).to_expression(expression_type=cls)
        return cls(data[SymbolicMathJSONKey.VALUES])


@dataclass(kw_only=True)
class ExpressionGraph(SubclassJSONSerializer):
    """
    The computation of a symbolic math value from the variables it depends on.
    """

    free_variables: list[FloatVariable]
    """
    The variables the value depends on, in the order :attr:`casadi_function` takes them.
    """

    casadi_function: ca.Function
    """
    Computes the value from the stacked :attr:`free_variables`.
    """

    @classmethod
    def from_expression(cls, *, expression: SymbolicMathType) -> Self:
        """
        :param expression: The value to capture the computation of.
        :return: The computation of `expression` from its free variables.
        """
        free_variables = expression.free_variables()
        casadi_function = ca.Function(
            cls.__name__,
            [ca.vertcat(*[variable.casadi_sx for variable in free_variables])],
            [ca.densify(expression.casadi_sx)],
        )
        return cls(free_variables=free_variables, casadi_function=casadi_function)

    def to_expression(
        self, *, expression_type: type[GenericSymbolicType]
    ) -> GenericSymbolicType:
        """
        :param expression_type: The type of the value this graph computes.
        :return: The value this graph computes, depending on :attr:`free_variables`.
        """
        arguments = ca.vertcat(
            *[variable.casadi_sx for variable in self.free_variables]
        )
        result = expression_type.from_casadi_sx(
            casadi_sx=self.casadi_function(arguments)
        )
        result.pinned_free_variables = list(self.free_variables)
        return result

    def to_json(self, **kwargs) -> dict[str, Any]:
        result = super().to_json(**kwargs)
        result[SymbolicMathJSONKey.FREE_VARIABLES] = [
            variable.to_json(**kwargs) for variable in self.free_variables
        ]
        result[SymbolicMathJSONKey.CASADI_FUNCTION] = self.casadi_function.serialize()
        return result

    @classmethod
    def _from_json(cls, *, data: dict[str, Any], **kwargs) -> Self:
        # registers the tracker in kwargs, so every variable below shares it
        FloatVariableTracker.from_kwargs(from_json_kwargs=kwargs)
        return cls(
            free_variables=[
                FloatVariable.from_json(data=variable_data, **kwargs)
                for variable_data in data[SymbolicMathJSONKey.FREE_VARIABLES]
            ],
            casadi_function=ca.Function.deserialize(
                data[SymbolicMathJSONKey.CASADI_FUNCTION]
            ),
        )


# %% scalars, vectors and matrices


@dataclass(kw_only=True, eq=False, init=False, repr=False)
class Scalar(SerializableSymbolicMathType):
    """
    A symbolic type representing a scalar value.
    """

    def __init__(self, data: ScalarData = 0):
        self.casadi_sx = to_sx(data)
        super().__post_init__()

    def _verify_type(self):
        if self.casadi_sx.shape != (1, 1):
            raise NotScalerError(actual_dimensions=self.casadi_sx.shape)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({str(self)})"

    # %% Boolean operations
    @classmethod
    def const_false(cls) -> Self:
        return cls(False)

    @classmethod
    def const_trinary_unknown(cls) -> Self:
        return cls(0.5)

    @classmethod
    def const_true(cls) -> Self:
        return cls(True)

    def is_constant_true(self) -> bool:
        """
        Determine whether the scalar is constantly true.
        """
        return self.casadi_sx.is_one()

    def is_constant_unknown(self) -> bool:
        """
        Determine whether the scalar is constantly unknown.
        """
        return self.is_constant() and bool(self == 0.5)

    def is_constant_false(self) -> bool:
        """
        Determine whether the scalar is constantly false.
        """
        return self.casadi_sx.is_zero()

    def is_true(self) -> Scalar:
        """
        :return: An expression that is True wherever this one is the trinary True.
        """
        return Scalar.from_casadi_sx(
            casadi_sx=ca.SX.binary(ca.OP_EQ, self.casadi_sx, ca.SX(True))
        )

    def is_not_true(self) -> Scalar:
        """
        :return: maps True -> False, UNKNOW/False -> True
        """
        return trinary_logic_not(self.is_true())

    def is_false(self) -> Scalar:
        """
        :return: An expression that is True wherever this one is the trinary False.
        """
        return Scalar.from_casadi_sx(
            casadi_sx=ca.SX.binary(ca.OP_EQ, self.casadi_sx, ca.SX(False))
        )

    def is_not_false(self) -> Scalar:
        """
        :return: maps False -> True, UNKNOW/True -> False
        """
        return trinary_logic_not(self.is_false())

    def is_unknown(self) -> Scalar:
        """
        :return: An expression that is True wherever this one is the trinary Unknown.
        """
        return Scalar.from_casadi_sx(
            casadi_sx=ca.SX.binary(ca.OP_EQ, self.casadi_sx, ca.SX(0.5))
        )

    def __bool__(self) -> bool:
        """
        Evaluates the object as a boolean value, implementing the `__bool__` special
        method.

        If the expression is scalar and constant, it is evaluated as a python bool. This
        allows comparisons to work as expected, e.g. `if x > 0:` If the expression is
        scaler, non-constant and an ==, we use casadi's equivalent.     This allows
        `2*FloatVariable("a") == FloatVariable("a")*2` to work as expected.
        """
        if self.is_constant():
            return bool(self.to_np())
        elif self.casadi_sx.op() == ca.OP_EQ:
            # not evaluating bool would cause all expressions containing == to be evaluated to True, because they are not None
            # this can cause a lot of unintended bugs, therefore we try to evaluate it
            left = self.casadi_sx.dep(0)
            right = self.casadi_sx.dep(1)
            return ca.is_equal(ca.simplify(left), ca.simplify(right), 5)
        elif self.casadi_sx.op() == ca.OP_NE:
            # same with !=
            left = self.casadi_sx.dep(0)
            right = self.casadi_sx.dep(1)
            return not ca.is_equal(ca.simplify(left), ca.simplify(right), 5)
        raise HasFreeVariablesError(variables=self.free_variables())

    def __neg__(self) -> Scalar:
        return Scalar.from_casadi_sx(casadi_sx=ca.SX.unary(ca.OP_NEG, self.casadi_sx))

    def __invert__(self) -> Scalar:
        return Scalar.from_casadi_sx(casadi_sx=ca.SX.unary(ca.OP_NOT, self.casadi_sx))

    def __and__(self, other: Scalar | FloatVariable) -> Scalar:
        if is_constant_false(self):
            return self
        if is_constant_false(other):
            return other
        return Scalar.from_casadi_sx(
            casadi_sx=ca.SX.binary(ca.OP_AND, to_sx(self), to_sx(other))
        )

    def __or__(self, other: Scalar | FloatVariable) -> Scalar:
        if is_constant_true(self):
            return self
        if is_constant_true(other):
            return other
        return Scalar.from_casadi_sx(
            casadi_sx=ca.SX.binary(ca.OP_OR, to_sx(self), to_sx(other))
        )

    # %% Comparison operations
    def _compare(self, *, other: ScalarData, op_f: Callable) -> Scalar:
        """
        Compare this scalar with another value using the given operator function.

        :param other: Value to compare with.
        :param op_f: Operator function to apply.
        :return: A scalar expression representing the result of the comparison.
        """
        left = to_sx(self)
        right = to_sx(other)
        result = op_f(left, right)
        return Scalar.from_casadi_sx(casadi_sx=result)

    def __eq__(self, other: ScalarData) -> Scalar:
        """
        Compare for equality.

        :param other: Value to compare with.
        :return: A scalar representing the equality comparison.
        """
        return self._compare(other=other, op_f=partial(ca.SX.binary, ca.OP_EQ))

    def __ne__(self, other: ScalarData) -> Scalar:
        """
        Compare for inequality.

        :param other: Value to compare with.
        :return: A scalar representing the inequality comparison.
        """
        return self._compare(other=other, op_f=partial(ca.SX.binary, ca.OP_NE))

    def __le__(self, other: ScalarData) -> Scalar:
        """
        Compare for less than or equal to.

        :param other: Value to compare with.
        :return: A scalar representing the comparison result.
        """
        return self._compare(other=other, op_f=partial(ca.SX.binary, ca.OP_LE))

    def __lt__(self, other: ScalarData) -> Scalar:
        """
        Compare for less than.

        :param other: Value to compare with.
        :return: A scalar representing the comparison result.
        """
        return self._compare(other=other, op_f=partial(ca.SX.binary, ca.OP_LT))

    def __ge__(self, other: ScalarData) -> Scalar:
        """
        Compare for greater than or equal to.

        :param other: Value to compare with.
        :return: A scalar representing the comparison result.
        """
        return self._compare(
            other=other, op_f=lambda left, right: ca.SX.binary(ca.OP_LE, right, left)
        )

    def __gt__(self, other: ScalarData) -> Scalar:
        """
        Compare for greater than.

        :param other: Value to compare with.
        :return: A scalar representing the comparison result.
        """
        return self._compare(
            other=other, op_f=lambda left, right: ca.SX.binary(ca.OP_LT, right, left)
        )

    # %% Arithmatic operations
    def __float__(self):
        if not self.is_constant():
            raise HasFreeVariablesError(variables=self.free_variables())
        return float(self._casadi_sx)

    def hessian(self, *, variables: Iterable[FloatVariable]) -> Matrix:
        """
        Calculate the Hessian matrix of a given expression with respect to specified
        variables.

        The function computes the second-order partial derivatives (Hessian matrix) for
        a provided mathematical expression using the specified variables. It utilizes a
        symbolic library for the internal operations to generate the Hessian.

        :param variables: An iterable containing the variables with respect to which the
            derivatives are calculated.
        :return: The resulting Hessian matrix as an expression.
        """
        expressions = self.casadi_sx
        return Matrix(ca.hessian(expressions, to_sx(variables))[0])

    def _binary(self, *, other, op: Callable[[ca.SX, ca.SX], ca.SX]):
        if not isinstance(other, ScalarData):
            return NotImplemented
        a = to_sx(self)
        b = to_sx(other)
        return Scalar.from_casadi_sx(casadi_sx=op(a, b))

    def _rbinary(self, *, other, op: Callable[[ca.SX, ca.SX], ca.SX]):
        if not isinstance(other, ScalarData):
            return NotImplemented
        a = to_sx(other)
        b = to_sx(self)
        return Scalar.from_casadi_sx(casadi_sx=op(a, b))

    def __add__(self, other: ScalarData) -> Scalar:
        return self._binary(other=other, op=partial(ca.SX.binary, ca.OP_ADD))

    def __radd__(self, other: ScalarData) -> Scalar:
        return self._rbinary(other=other, op=partial(ca.SX.binary, ca.OP_ADD))

    def __sub__(self, other: ScalarData) -> Scalar:
        return self._binary(other=other, op=partial(ca.SX.binary, ca.OP_SUB))

    def __rsub__(self, other: ScalarData) -> Scalar:
        return self._rbinary(other=other, op=partial(ca.SX.binary, ca.OP_SUB))

    def __mul__(self, other: ScalarData) -> Scalar:
        return self._binary(other=other, op=partial(ca.SX.binary, ca.OP_MUL))

    def __rmul__(self, other: ScalarData) -> Scalar:
        return self._rbinary(other=other, op=partial(ca.SX.binary, ca.OP_MUL))

    def __truediv__(self, other: ScalarData) -> Scalar:
        return self._binary(other=other, op=partial(ca.SX.binary, ca.OP_DIV))

    def __rtruediv__(self, other: ScalarData) -> Scalar:
        return self._rbinary(other=other, op=partial(ca.SX.binary, ca.OP_DIV))

    def __pow__(self, other: ScalarData) -> Scalar:
        return self._binary(other=other, op=partial(ca.SX.binary, ca.OP_POW))

    def __rpow__(self, other: ScalarData) -> Scalar:
        return self._rbinary(other=other, op=partial(ca.SX.binary, ca.OP_POW))

    def __floordiv__(self, other: ScalarData) -> Scalar:
        return self._binary(other=other, op=lambda a, b: ca.floor(to_sx(a) / to_sx(b)))

    def __rfloordiv__(self, other: ScalarData) -> Scalar:
        return self._rbinary(other=other, op=lambda a, b: ca.floor(to_sx(a) / to_sx(b)))

    def __mod__(self, other: ScalarData) -> Scalar:
        return self._binary(other=other, op=partial(ca.SX.binary, ca.OP_FMOD))

    def __rmod__(self, other: ScalarData) -> Scalar:
        return self._rbinary(other=other, op=partial(ca.SX.binary, ca.OP_FMOD))


@dataclass(kw_only=True, eq=False, init=False, repr=False)
class FloatVariable(Scalar):
    """
    A symbolic expression representing a single float variable.

    Applying any operation on a FloatVariable results in a Scalar.
    """

    name: str = field(kw_only=True)

    id: UUID = field(kw_only=True, default_factory=uuid4)
    """
    Identifies this variable in serialized expressions, unlike :attr:`name`, which
    several variables may share.
    """

    _registry: ClassVar[weakref.WeakValueDictionary[int, FloatVariable]] = (
        weakref.WeakValueDictionary()
    )
    """
    The living FloatVariable instances, by the hash of their casadi symbol.

    Needed to recreate the FloatVariables from a casadi expression.
    .. warning:: Does not ensure that two FloatVariable instances are identical.
    """

    _registry_by_id: ClassVar[weakref.WeakValueDictionary[UUID, FloatVariable]] = (
        weakref.WeakValueDictionary()
    )
    """
    The living FloatVariable instances, by their :attr:`id`.
    """

    resolve: Callable[[], float] | None = field(default=None, init=False)
    """
    This is called by SymbolicType.evaluate().

    Subclasses should set it to return the current float value for this variable.
    """

    def __init__(self, name: str, id: UUID | None = None):
        """
        :param name: The name of the variable.
        :param id: The id of the variable, a new one if None.
        """
        self.name = name
        self.id = uuid4() if id is None else id
        casadi_sx = ca.SX.sym(self.name)
        self._registry[casadi_sx.element_hash()] = self
        self._registry_by_id[self.id] = self
        self.casadi_sx = casadi_sx
        self.pinned_free_variables = [self]

    def _value_to_json(self, **kwargs) -> dict[str, Any]:
        return {
            SymbolicMathJSONKey.ID: to_json(self.id),
            SymbolicMathJSONKey.NAME: self.name,
        }

    @classmethod
    def _from_json(cls, *, data: dict[str, Any], **kwargs) -> Self:
        """
        :return: The variable with the serialized id, if one was already deserialized
            from this document or is alive in this process, else a new one.
        """
        tracker = FloatVariableTracker.from_kwargs(from_json_kwargs=kwargs)
        variable_id = from_json(data[SymbolicMathJSONKey.ID])
        if tracker.has(key=variable_id):
            return tracker.get(key=variable_id)
        variable = cls(name=data[SymbolicMathJSONKey.NAME], id=variable_id)
        tracker.add(key=variable_id, tracked_object=variable)
        return variable

    def __copy__(self) -> Scalar:
        """
        A variable cannot be copied as a variable: a copy that is then changed is no
        longer that variable. Copying yields a plain expression over the same symbol,
        which is what every other operation on a variable returns.

        :return: An expression over the same symbol.
        """
        return Scalar.from_casadi_sx(casadi_sx=copy.copy(self.casadi_sx))

    @classmethod
    def create_with_resolver(cls, *, name: str, resolver: Callable[[], float]) -> Self:
        """
        Creates a FloatVariable with a resolver function that is called when the
        variable is evaluated.

        :param name: name of the variable
        :param resolver: callable that returns the value of the variable
        :return: the FloatVariable
        """
        self = cls(name)
        self.resolve = resolver
        return self

    def __str__(self):
        return str(self.name)

    def __repr__(self):
        return f"Variable({self})"

    def __hash__(self):
        return hash(self.casadi_sx)


@dataclass(kw_only=True)
class FloatVariableTracker(DeserializedObjectTracker[UUID, FloatVariable]):
    """
    The float variables deserialized from one JSON document, by their id.

    A variable the document did not create is looked up among the variables alive in
    this process.
    """

    def _has_untracked(self, *, key: UUID) -> bool:
        return key in FloatVariable._registry_by_id

    def _get_untracked(self, *, key: UUID, name: Any = None) -> FloatVariable:
        return FloatVariable._registry_by_id[key]


@dataclass(kw_only=True, eq=False, repr=False)
class Vector(SerializableSymbolicMathType):
    """
    A vector of symbolic expressions.

    Should behave like a numpy array with one dimension.
    """

    def __init__(
        self,
        data: VectorData | None = None,
    ):
        if data is None:
            data = []
        self.casadi_sx = to_sx(data)
        super().__post_init__()

    def _verify_type(self):
        """
        In numpy a 1d array acts like a matrix with a single column.

        Since casadi is always 2d, we reshape the vector to be a single column matrix.
        """
        if self.shape[0] == 1:
            self._casadi_sx = self._casadi_sx.T
        if self.shape[1] != 1 and self.shape != (0, 0):
            raise NotColumnVectorError(actual_dimensions=self.shape)

    @classmethod
    def zeros(cls, *, size: int) -> Self:
        return cls(np.zeros(size))

    @classmethod
    def ones(cls, *, size: int) -> Self:
        return cls(np.ones(size))

    def __iter__(self):
        """
        Iterate over the elements of the vector, yielding Scalar objects.

        This mirrors NumPy's behavior for 1D arrays where iteration returns individual
        scalar elements in order of the first axis.
        """
        for i in range(self.shape[0]):
            yield self[i]

    def __add__(self, other: ScalarData | VectorData) -> Self:
        return Vector.from_casadi_sx(
            casadi_sx=ca.SX.binary(ca.OP_ADD, to_sx(self), to_sx(other))
        )

    def __sub__(self, other: ScalarData | VectorData) -> Self:
        return Vector.from_casadi_sx(
            casadi_sx=ca.SX.binary(ca.OP_SUB, to_sx(self), to_sx(other))
        )

    def __mul__(self, other: ScalarData | VectorData) -> Self:
        return Vector.from_casadi_sx(
            casadi_sx=ca.SX.binary(ca.OP_MUL, to_sx(self), to_sx(other))
        )

    def __truediv__(self, other: ScalarData | VectorData) -> Self:
        return Vector.from_casadi_sx(
            casadi_sx=ca.SX.binary(ca.OP_DIV, to_sx(self), to_sx(other))
        )

    def __pow__(self, other: ScalarData | VectorData) -> Self:
        return Vector.from_casadi_sx(
            casadi_sx=ca.SX.binary(ca.OP_POW, to_sx(self), to_sx(other))
        )

    def __floordiv__(self, other: ScalarData | VectorData) -> Self:
        return Vector.from_casadi_sx(casadi_sx=ca.floor(to_sx(self) / to_sx(other)))

    def __mod__(self, other: ScalarData | VectorData) -> Self:
        return fmod(self, other)

    def dot(self, *, other: GenericSymbolicType) -> Scalar | Vector:
        """
        Same as numpy dot.
        """
        if isinstance(other, Matrix):  # copy numpy logic, where vectors only have 1 dim
            return Vector.from_casadi_sx(
                casadi_sx=ca.mtimes(to_sx(self).T, to_sx(other))
            )
        if isinstance(other, Vector):
            return Scalar.from_casadi_sx(
                casadi_sx=ca.mtimes(to_sx(self).T, to_sx(other))
            )
        raise UnsupportedOperationError(
            operation=MathematicalOperation.DOT_PRODUCT, left=self, right=other
        )

    def __matmul__(self, other: GenericSymbolicType) -> GenericSymbolicType:
        return self.dot(other=other)

    # %% Comparison operations
    def __eq__(self, other: Vector) -> Vector | bool:
        if self.is_constant() and other.is_constant():
            return self.to_np() == other.to_np()
        return Vector.from_casadi_sx(
            casadi_sx=ca.SX.binary(ca.OP_EQ, to_sx(self), to_sx(other))
        )

    def __le__(self, other: Vector) -> Self:
        return self.from_casadi_sx(
            casadi_sx=ca.SX.binary(ca.OP_LE, to_sx(self), to_sx(other))
        )

    def __lt__(self, other: Vector) -> Self:
        return self.from_casadi_sx(
            casadi_sx=ca.SX.binary(ca.OP_LT, to_sx(self), to_sx(other))
        )

    def __ge__(self, other: Vector) -> Self:
        return self.from_casadi_sx(
            casadi_sx=ca.SX.binary(ca.OP_LE, to_sx(other), to_sx(self))
        )

    def __gt__(self, other: Vector) -> Self:
        return self.from_casadi_sx(
            casadi_sx=ca.SX.binary(ca.OP_LT, to_sx(other), to_sx(self))
        )

    def euclidean_distance(self, *, other: Self) -> Scalar:
        difference = self - other
        distance = difference.norm()
        return distance

    def norm(self) -> Scalar:
        """
        Computes the 2-norm (Euclidean norm) of the current object.

        :return: The 2-norm of the object, represented as a `Scalar` type.
        """
        return Scalar.from_casadi_sx(casadi_sx=ca.norm_2(to_sx(self)))

    def scale(self, *, a: ScalarData) -> Vector:
        """
        Scales the current vector proportionally based on the provided scalar value.

        :param a: A scalar value used to scale the vector
        :return: A new vector resulting from the scaling operation
        """
        return self.safe_division(other=self.norm()) * a

    def concatenate(self, *, other: Vector) -> Vector:
        """
        Concatenates the calling vector object with another vector, resulting in a
        single unified vector.

        :param other: The vector to concatenate with the current vector.
        :return: A new vector object representing the combined result of the two
            vectors.
        """
        return Vector.from_casadi_sx(casadi_sx=ca.vertcat(to_sx(self), to_sx(other)))


@dataclass(kw_only=True, eq=False, repr=False)
class Matrix(SerializableSymbolicMathType):
    """
    A matrix of symbolic expressions.

    Should behave like a 2d numpy array.
    """

    def __init__(
        self,
        data: VectorData | MatrixData | None = None,
    ):
        if data is None:
            data = []
        self.casadi_sx = to_sx(data)
        super().__post_init__()

    @classmethod
    def create_filled_with_variables(cls, *, shape: tuple[int, int], name: str) -> Self:
        data = []
        for row in range(shape[0]):
            row_data = []
            for col in range(shape[1]):
                row_data.append(FloatVariable(f"{name}_{row}_{col}"))
            data.append(row_data)
        return cls(data)

    def _verify_type(self):
        """
        Any shape is fine for a matrix.
        """

    def __iter__(self):
        """
        Iterate over the first axis of the matrix, yielding Vector rows.

        This mirrors NumPy's behavior for 2D arrays where iteration returns one Vector
        per row, in order, along axis 0.
        """
        for i in range(self.shape[0]):
            yield Vector.from_casadi_sx(casadi_sx=self.casadi_sx[i, :])

    def __add__(self, other: ScalarData | Vector | Matrix) -> Self:
        other_sx = self._broadcast_like_self(other=other)
        return Matrix.from_casadi_sx(
            casadi_sx=ca.SX.binary(ca.OP_ADD, self.casadi_sx, other_sx)
        )

    def __radd__(self, other: ScalarData | Vector | Matrix) -> Self:
        """
        :param other: The left operand.
        :return: The sum, which does not depend on the order of the operands.
        """
        return self + other

    def __sub__(self, other: ScalarData | Vector | Matrix) -> Self:
        other_sx = self._broadcast_like_self(other=other)
        return Matrix.from_casadi_sx(
            casadi_sx=ca.SX.binary(ca.OP_SUB, self.casadi_sx, other_sx)
        )

    def __rsub__(self, other: ScalarData | Vector | Matrix) -> Self:
        """
        :param other: The left operand, which this matrix is subtracted from.
        :return: The elementwise difference ``other - self``.
        """
        other_sx = self._broadcast_like_self(other=other)
        return Matrix.from_casadi_sx(
            casadi_sx=ca.SX.binary(ca.OP_SUB, other_sx, self.casadi_sx)
        )

    def __mul__(self, other: ScalarData | Vector | Matrix) -> Self:
        other_sx = self._broadcast_like_self(other=other)
        return Matrix.from_casadi_sx(
            casadi_sx=ca.SX.binary(ca.OP_MUL, self.casadi_sx, other_sx)
        )

    def __rmul__(self, other: ScalarData | Vector | Matrix) -> Self:
        """
        :param other: The left operand.
        :return: The elementwise product, which does not depend on the order of the operands.
        """
        return self * other

    def __truediv__(self, other: ScalarData | Vector | Matrix) -> Self:
        other_sx = self._broadcast_like_self(other=other)
        num = self.casadi_sx
        den = other_sx
        zero_den = ca.eq(den, 0)
        zero_num = ca.eq(num, 0)
        signed_inf = ca.sign(num) * ca.SX(np.inf)
        nan_const = ca.SX(np.nan)
        base_div = num / den
        # Where denominator is zero, use signed infinity; where both numerator and denominator are zero, use NaN
        result = ca.if_else(
            zero_den, ca.if_else(zero_num, nan_const, signed_inf), base_div
        )
        return Matrix.from_casadi_sx(casadi_sx=result)

    def __pow__(self, other: ScalarData | Vector | Matrix) -> Self:
        other_sx = self._broadcast_like_self(other=other)
        return Matrix.from_casadi_sx(
            casadi_sx=ca.SX.binary(ca.OP_POW, self.casadi_sx, other_sx)
        )

    def __floordiv__(self, other: ScalarData | Vector | Matrix) -> Self:
        other_sx = self._broadcast_like_self(other=other)
        num = self.casadi_sx
        den = other_sx
        zero_den = ca.eq(den, 0)
        # numpy: floor_divide by zero yields 0 and issues a warning; we mimic the value semantics
        div = ca.floor(num / den)
        result = ca.if_else(zero_den, ca.SX.zeros(*self.shape), div)
        return Matrix.from_casadi_sx(casadi_sx=result)

    def __mod__(self, other: ScalarData | Vector | Matrix) -> Self:
        other_sx = self._broadcast_like_self(other=other)
        num = self.casadi_sx
        den = other_sx
        zero_den = ca.eq(den, 0)
        mod_val = ca.fmod(num, den)
        result = ca.if_else(zero_den, ca.SX.zeros(*self.shape), mod_val)
        return Matrix.from_casadi_sx(casadi_sx=result)

    def dot(self, *, other: GenericSymbolicType) -> GenericSymbolicType:
        """
        Same as numpy dot.
        """
        return _create_return_type(other).from_casadi_sx(
            casadi_sx=ca.mtimes(to_sx(self), to_sx(other))
        )

    def __matmul__(self, other: GenericSymbolicType) -> GenericSymbolicType:
        return self.dot(other=other)

    # %% Comparison operations
    def __eq__(self, other: Matrix) -> Self | bool:
        if self.is_constant() and other.is_constant():
            return self.to_np() == other.to_np()
        return Matrix.from_casadi_sx(
            casadi_sx=ca.SX.binary(ca.OP_EQ, self.casadi_sx, other.casadi_sx)
        )

    def __le__(self, other: ScalarData | FloatVariable) -> Scalar:
        return Scalar.from_casadi_sx(
            casadi_sx=ca.SX.binary(ca.OP_LE, self.casadi_sx, to_sx(other))
        )

    def __lt__(self, other: ScalarData | FloatVariable) -> Scalar:
        return Scalar.from_casadi_sx(
            casadi_sx=ca.SX.binary(ca.OP_LT, self.casadi_sx, to_sx(other))
        )

    def __ge__(self, other: ScalarData | FloatVariable) -> Scalar:
        return Scalar.from_casadi_sx(
            casadi_sx=ca.SX.binary(ca.OP_LE, to_sx(other), self.casadi_sx)
        )

    def __gt__(self, other: ScalarData | FloatVariable) -> Scalar:
        return Scalar.from_casadi_sx(
            casadi_sx=ca.SX.binary(ca.OP_LT, to_sx(other), self.casadi_sx)
        )

    def _broadcast_like_self(self, *, other: SymbolicMathType) -> ca.SX:
        """
        Broadcast the other operand to match this matrix's shape for element-wise
        operations.

        Rules:
        - Scalar: allowed without change.
        - Vector: broadcast across rows, mirroring numpy behavior.
        - Matrix with identical shape: allowed.
        Otherwise, raise WrongDimensionsError.
        """
        other_sx = to_sx(other)
        if other_sx.is_scalar():
            return other_sx
        # Exact same shape → no broadcasting required
        if self.shape == other_sx.shape:
            return other_sx
        # Vector column broadcasting: 1d vectors in numpy behave like row vectors for broadcasting
        if isinstance(other, Vector) and other_sx.shape[0] == self.shape[0]:
            return ca.repmat(other_sx.T, self.shape[0], 1)
        # If we reach here, shapes are incompatible
        raise WrongDimensionsError(
            expected_dimensions=self.shape, actual_dimensions=other_sx.shape
        )

    @classmethod
    def zeros(cls, *, rows: int, columns: int) -> Self:
        """
        See numpy.zeros.
        """
        return cls.from_casadi_sx(casadi_sx=ca.SX.zeros(rows, columns))

    @classmethod
    def ones(cls, *, x: int, y: int) -> Self:
        """
        See numpy.ones.
        """
        return cls.from_casadi_sx(casadi_sx=ca.SX.ones(x, y))

    @classmethod
    def tri(cls, *, dimension: int) -> Self:
        """
        See numpy.tri.
        """
        return cls(data=np.tri(dimension))

    @classmethod
    def eye(cls, *, size: int) -> Self:
        """
        See numpy.eye.
        """
        return cls.from_casadi_sx(casadi_sx=ca.SX.eye(size))

    @classmethod
    def diag(cls, *, args: VectorData) -> Self:
        """
        See numpy.diag.
        """
        return cls.from_casadi_sx(casadi_sx=ca.diag(to_sx(args)))

    @classmethod
    def vstack(
        cls,
        *,
        list_of_matrices: VectorData | MatrixData,
    ) -> Self:
        """
        See numpy.vstack.
        """
        if len(list_of_matrices) == 0:
            return cls(data=[])
        return cls.from_casadi_sx(
            casadi_sx=ca.vertcat(*[to_sx(x) for x in list_of_matrices])
        )

    @classmethod
    def hstack(
        cls,
        *,
        list_of_matrices: VectorData | MatrixData,
    ) -> Self:
        """
        See numpy.hstack.
        """
        if len(list_of_matrices) == 0:
            return cls(data=[])
        return cls.from_casadi_sx(
            casadi_sx=ca.horzcat(*[to_sx(x) for x in list_of_matrices])
        )

    @classmethod
    def diag_stack(
        cls,
        *,
        list_of_matrices: VectorData | MatrixData,
    ) -> Self:
        """
        See numpy.diag_stack.
        """
        num_rows = int(math.fsum(e.shape[0] for e in list_of_matrices))
        num_columns = int(math.fsum(e.shape[1] for e in list_of_matrices))
        combined_matrix = Matrix.zeros(rows=num_rows, columns=num_columns)
        row_counter = 0
        column_counter = 0
        for matrix in list_of_matrices:
            combined_matrix[
                row_counter : row_counter + matrix.shape[0],
                column_counter : column_counter + matrix.shape[1],
            ] = matrix
            row_counter += matrix.shape[0]
            column_counter += matrix.shape[1]
        return combined_matrix

    def remove(self, *, rows: list[int], columns: list[int]):
        """
        Removes the specified rows and columns from the matrix.

        :param rows: Row ids to be removed
        :param columns: Column ids to be removed
        """
        self.casadi_sx.remove(rows, columns)

    def sum(self) -> Scalar:
        """
        The equivalent to _np.sum(matrix)
        """
        return Scalar.from_casadi_sx(casadi_sx=ca.sum1(ca.sum2(self.casadi_sx)))

    def sum_row(self) -> Self:
        """
        The equivalent to _np.sum(matrix, axis=0)
        """
        return Vector.from_casadi_sx(casadi_sx=ca.sum1(self.casadi_sx))

    def sum_column(self) -> Self:
        """
        The equivalent to _np.sum(matrix, axis=1)
        """
        return Vector.from_casadi_sx(casadi_sx=ca.sum2(self.casadi_sx))

    def trace(self) -> Scalar:
        """
        See numpy.trace.
        """
        if not self.is_square():
            raise NotSquareMatrixError(actual_dimensions=self.casadi_sx.shape)
        s = 0
        for i in range(self.casadi_sx.shape[0]):
            s += self.casadi_sx[i, i]
        return Scalar(s)

    def det(self) -> Scalar:
        """
        See numpy.linalg.det.
        """
        if not self.is_square():
            raise NotSquareMatrixError(actual_dimensions=self.casadi_sx.shape)
        return Scalar(ca.det(self.casadi_sx))

    def is_square(self) -> bool:
        return self.casadi_sx.shape[0] == self.casadi_sx.shape[1]

    @property
    def T(self) -> Self:
        """
        :return: the Transpose of the matrix.
        """
        return Matrix.from_casadi_sx(casadi_sx=self.casadi_sx.T)

    def reshape(self, *, new_shape: tuple[int, int]) -> Self:
        """
        See numpy.reshape.
        """
        rows, cols = new_shape
        # CasADi uses column-major ordering for reshape, whereas NumPy use row-major ordering. To emulate NumPy's
        # behavior, we transpose before and after reshaping with swapped dims.
        reshaped = ca.reshape(self.casadi_sx.T, cols, rows).T
        return Matrix.from_casadi_sx(casadi_sx=reshaped)

    def inverse(self) -> Matrix:
        """
        Computes the matrix inverse.

        Only works if the expression is square.
        """
        if not self.is_square():
            raise NotSquareMatrixError(actual_dimensions=self.shape)
        return Matrix(ca.inv(self.casadi_sx))

    def kron(self, *, other: Matrix) -> Self:
        """
        Compute the Kronecker product of two given matrices.

        The Kronecker product is a block matrix construction, derived from the direct
        product of two matrices. It combines the entries of the first matrix (`m1`) with
        each entry of the second matrix (`m2`) by a rule of scalar multiplication. This
        operation extends to any two matrices of compatible shapes.

        :param other: The second matrix to be used in calculating the Kronecker product.
            Supports symbolic or numerical matrix types.
        :return: An SymbolicMathType representing the resulting Kronecker product as a
            symbolic or numerical matrix of appropriate size.
        """
        m1 = to_sx(self)
        m2 = to_sx(other)
        return Matrix(ca.kron(m1, m2))


def _create_return_type(input_type: SymbolicMathType) -> type[SymbolicMathType]:
    """
    Determines the return type based on the given input type.

    This function analyzes the `input_type` parameter to decide the appropriate return
    type. If `input_type` is an instance of specific types such as `FloatVariable`,
    `int`, `float`, `bool`, or `IntEnum`, the function returns the `Scalar` type. For
    any other type, it returns the type of the given `input_type`.

    :param input_type: The input symbolic math type object to determine the
        corresponding return type.
    :return: The determined return type, either `Scalar` for specific input types or the
        same type as `input_type` for others.
    """
    if isinstance(input_type, (FloatVariable, int, float, bool, IntEnum)):
        return Scalar
    else:
        return type(input_type)


def to_sx(
    data: (
        NumericalScalar
        | NumericalVector
        | NumericalMatrix
        | Iterable[FloatVariable]
        | SymbolicMathType
        | SparseData
    ),
) -> ca.SX:
    """
    Tries to turn anything into a casadi SX object.

    :param data: input data to be converted to SX
    :return: casadi SX object
    """
    if isinstance(data, ca.SX):
        return data
    if isinstance(data, SymbolicMathType):
        return data.casadi_sx
    if isinstance(data, NumericalScalar):
        return ca.SX(data)
    return array_like_to_casadi_sx(data)


def array_like_to_casadi_sx(data: VectorData | SparseData) -> ca.SX:
    """
    Converts a given array-like data structure into a CasADi SX matrix.

    The input data can be a list, tuple, or numpy array. Based on the structure of the
    input data, the function determines the dimensions of the resulting CasADi SX object
    and populates it with values using the `to_sx` function.

    :param data: Input array-like data. It can be a 1D or 2D array-like structure, such
        as a list, tuple, or numpy array.
    :return: A CasADi SX object representation of the input data.
    """
    if sp.issparse(data):
        return ca.SX(data)
    x = len(data)
    if x == 0:
        return ca.SX()
    first = data[0]
    is_row_like = isinstance(first, (list, tuple, np.ndarray))
    y = len(first) if is_row_like else 1
    try:
        # Attempt to convert to a numeric numpy array. This raises if mixed/object.
        # Note: np.array(..., dtype=float) will fail on symbolic entries.
        if is_row_like:
            arr = np.array(data, dtype=float)
            if arr.ndim != 2:
                # Fall back if irregular nesting
                raise ValueError
        else:
            arr = np.array(data, dtype=float).reshape((-1, 1))
        # Verify that conversion did not introduce non-finite values (e.g., from symbolic SX)
        if not np.isfinite(arr).all():
            raise ValueError
        # CasADi fast conversion: DM -> SX
        return ca.SX(ca.DM(arr))
    except Exception:
        # Mixed/symbolic path
        pass
    if is_row_like:
        # Flatten in column-major order to align with CasADi reshape semantics
        # This ensures that element [i][j] from input ends up at (i, j) in the SX matrix.
        flat = []
        for j in range(y):
            for i in range(x):
                flat.append(to_sx(data[i][j]))
        stacked = ca.vertcat(*flat) if flat else ca.SX()
        return ca.reshape(stacked, x, y)
    else:
        # Column vector
        flat = [to_sx(data[i]) for i in range(x)]
        return ca.vertcat(*flat) if flat else ca.SX(x, 1)


def _unary_function_wrapper(
    operation: int, name: str
) -> Callable[[GenericSymbolicType], GenericSymbolicType]:
    """
    Wraps a unary casadi operation into a function on symbolic types that returns the
    type it was given.

    :param operation: The casadi operation code, one of the ``ca.OP_*`` constants.
    :param name: The name of the returned function.
    :return: The function applying the operation element-wise.
    """

    def f(x: GenericSymbolicType) -> GenericSymbolicType:
        return _create_return_type(x).from_casadi_sx(
            casadi_sx=ca.SX.unary(operation, to_sx(x))
        )

    f.__name__ = name
    f.__doc__ = (
        f"Applies {f.__name__} to the expression. Look at numpy for documentation."
    )
    return f


def _binary_function_wrapper(
    operation: int, name: str
) -> Callable[[GenericSymbolicType, GenericSymbolicType], GenericSymbolicType]:
    """
    Wraps a binary casadi operation into a function on symbolic types that returns the
    type of its first argument.

    :param operation: The casadi operation code, one of the ``ca.OP_*`` constants.
    :param name: The name of the returned function.
    :return: The function applying the operation element-wise.
    """

    def f(x: GenericSymbolicType, y: GenericSymbolicType) -> GenericSymbolicType:
        return _create_return_type(x).from_casadi_sx(
            casadi_sx=ca.SX.binary(operation, to_sx(x), to_sx(y))
        )

    f.__name__ = name
    f.__doc__ = (
        f"Applies {f.__name__} to the expression. Look at numpy for documentation."
    )
    return f


def create_float_variables(
    names: list[str] | int,
) -> list[FloatVariable]:
    """
    Generates a list of symbolic objects based on the input names or an integer value.

    This function takes either a list of names or an integer. If an integer is provided,
    it generates symbolic objects with default names in the format `s_<index>` for
    numbers up to the given integer. If a list of names is provided, it generates
    symbolic objects for each name in the list.

    :param names: A list of strings representing names of variables or an integer
        specifying the number of variables to generate.
    :return: A list of symbolic objects created based on the input.
    """
    if isinstance(names, int):
        names = [f"s_{i}" for i in range(names)]
    return [FloatVariable(name=x) for x in names]


def diag(args: VectorData | MatrixData) -> Matrix:
    """
    Places the input along the diagonal of a matrix.

    :param args: A vector, list of scalars, or nested lists representing a matrix.
    :return: A square matrix with the input values on its main diagonal.
    """
    return Matrix.diag(args=args)


def vstack(args: VectorData | MatrixData) -> Matrix:
    """
    Stacks vectors or matrices vertically into a single matrix.

    :param args: A sequence of vectors or matrices with matching column sizes.
    :return: A new matrix containing the inputs stacked by rows.
    """
    return Matrix.vstack(list_of_matrices=args)


def hstack(args: VectorData | MatrixData) -> Matrix:
    """
    Stacks vectors or matrices horizontally into a single matrix.

    :param args: A sequence of vectors or matrices with matching row sizes.
    :return: A new matrix containing the inputs stacked by columns.
    """
    return Matrix.hstack(list_of_matrices=args)


def diag_stack(args: VectorData | MatrixData) -> Matrix:
    """
    Builds a block diagonal matrix from the provided inputs.

    :param args: A sequence of vectors or matrices to place on the block diagonal.
    :return: A block diagonal matrix.
    """
    return Matrix.diag_stack(list_of_matrices=args)


def concatenate(*vectors: Vector) -> Vector:
    """
    Concatenates multiple vectors into a single vector.

    :param vectors: The vectors to concatenate in order.
    :return: A new vector with all inputs concatenated.
    """
    return Vector.from_casadi_sx(casadi_sx=ca.vertcat(*[to_sx(v) for v in vectors]))


# %% basic math
abs = _unary_function_wrapper(ca.OP_FABS, "fabs")


def max(
    arg1: GenericSymbolicType, arg2: GenericSymbolicType | None = None
) -> GenericSymbolicType:
    """
    Returns the maximum element-wise value.

    - With one argument, returns the maximum value across all elements.
    - With two arguments, returns the element-wise maximum.

    :param arg1: The first expression.
    :param arg2: Optional second expression.
    :return: The resulting expression with maximum values.
    """
    if arg2 is None:
        return Scalar.from_casadi_sx(casadi_sx=ca.mmax(to_sx(arg1)))
    return _create_return_type(arg1).from_casadi_sx(
        casadi_sx=ca.SX.binary(ca.OP_FMAX, to_sx(arg1), to_sx(arg2))
    )


def min(
    arg1: GenericSymbolicType, arg2: GenericSymbolicType | None = None
) -> GenericSymbolicType:
    """
    Returns the minimum element-wise value.

    - With one argument, returns the minimum value across all elements.
    - With two arguments, returns the element-wise minimum.

    :param arg1: The first expression.
    :param arg2: Optional second expression.
    :return: The resulting expression with minimum values.
    """
    if arg2 is None:
        return Scalar.from_casadi_sx(casadi_sx=ca.mmin(to_sx(arg1)))
    return _create_return_type(arg1).from_casadi_sx(
        casadi_sx=ca.SX.binary(ca.OP_FMIN, to_sx(arg1), to_sx(arg2))
    )


def limit(
    x: GenericSymbolicType, lower_limit: ScalarData, upper_limit: ScalarData
) -> GenericSymbolicType:
    """
    Clamps values to the closed interval [lower_limit, upper_limit].

    :param x: The expression to clamp.
    :param lower_limit: The lower bound.
    :param upper_limit: The upper bound.
    :return: The clamped expression.
    """
    return max(lower_limit, min(upper_limit, x))


def dot(
    e1: GenericVectorOrMatrixType, e2: GenericVectorOrMatrixType
) -> GenericVectorOrMatrixType:
    """
    Computes the dot product following NumPy semantics.

    :param e1: The left vector or matrix.
    :param e2: The right vector or matrix.
    :return: The dot product result.
    """
    return e1.dot(other=e2)


def sum(*expressions: ScalarData) -> Scalar:
    """
    Sums the provided scalar expressions.

    :param expressions: The values to add.
    :return: The total as a scalar expression.
    """
    return Scalar(ca.sum(to_sx(expressions)))


floor = _unary_function_wrapper(ca.OP_FLOOR, "floor")
ceil = _unary_function_wrapper(ca.OP_CEIL, "ceil")
sign = _unary_function_wrapper(ca.OP_SIGN, "sign")
exp = _unary_function_wrapper(ca.OP_EXP, "exp")
log = _unary_function_wrapper(ca.OP_LOG, "log")
sqrt = _unary_function_wrapper(ca.OP_SQRT, "sqrt")

fmod = _binary_function_wrapper(ca.OP_FMOD, "fmod")


# %% trigonometry
def normalize_angle_positive(angle: ScalarData) -> Scalar:
    """
    Normalizes the angle to be 0 to 2*pi It takes and returns radians.
    """
    return fmod(fmod(angle, 2.0 * ca.pi) + 2.0 * ca.pi, 2.0 * ca.pi)


def normalize_angle(angle: ScalarData) -> Scalar:
    """
    Normalizes the angle to be -pi to +pi It takes and returns radians.
    """
    a = normalize_angle_positive(angle)
    return if_greater(a, ca.pi, a - 2.0 * ca.pi, a)


def shortest_angular_distance(from_angle: ScalarData, to_angle: ScalarData) -> Scalar:
    """
    Given 2 angles, this returns the shortest angular difference.

    The inputs and outputs are radians.

    The result would always be -pi <= result <= pi. Adding the result to "from" will
    always get you an equivalent angle to "to".
    """
    return normalize_angle(to_angle - from_angle)


def safe_acos(angle: GenericSymbolicType) -> GenericSymbolicType:
    """
    Limits the angle between -1 and 1 to avoid acos becoming NaN.
    """
    angle = limit(angle, -1, 1)
    return acos(angle)


cos = _unary_function_wrapper(ca.OP_COS, "cos")
sin = _unary_function_wrapper(ca.OP_SIN, "sin")
tan = _unary_function_wrapper(ca.OP_TAN, "tan")
cosh = _unary_function_wrapper(ca.OP_COSH, "cosh")
sinh = _unary_function_wrapper(ca.OP_SINH, "sinh")
acos = _unary_function_wrapper(ca.OP_ACOS, "acos")
atan2 = _binary_function_wrapper(ca.OP_ATAN2, "atan2")


# %% other


def solve_for(
    expression: SymbolicMathType,
    target_value: float,
    start_value: float = 0.0001,
    max_tries: int = 10000,
    eps: float = 1e-10,
    max_step: float = 1,
) -> float:
    """
    Solves for a value `x` such that the given mathematical expression, when evaluated
    at `x`, is approximately equal to the target value. The solver iteratively adjusts
    the value of `x` using a numerical approach based on the derivative of the
    expression.

    :param expression: The mathematical expression to solve. It is assumed to be
        differentiable.
    :param target_value: The value that the expression is expected to approximate.
    :param start_value: The initial guess for the iterative solver. Defaults to 0.0001.
    :param max_tries: The maximum number of iterations the solver will perform. Defaults
        to 10000.
    :param eps: The maximum tolerated absolute error for the solution. If the difference
        between the computed value and the target value is less than `eps`, the solution
        is considered valid. Defaults to 1e-10.
    :param max_step: The maximum adjustment to the value of `x` at each iteration step.
        Defaults to 1.
    :return: The estimated value of `x` that solves the equation for the given
        expression and target value.
    :raises ValueError: If no solution is found within the allowed number of steps or if
        convergence criteria are not met.
    """
    f_dx = expression.jacobian(variables=expression.free_variables()).compile()
    f = expression.compile()
    x = start_value
    for tries in range(max_tries):
        err = f(np.array([x]))[0] - target_value
        if builtins.abs(err) < eps:
            return x
        slope = f_dx(np.array([x]))[0]
        if slope == 0:
            if start_value > 0:
                slope = -0.001
            else:
                slope = 0.001
        x -= builtins.max(builtins.min(err / slope, max_step), -max_step)
    raise ValueError("no solution found")


def gauss(n: ScalarData) -> Scalar:
    """
    Calculate the sum of the first `n` natural numbers using the Gauss formula.

    This function computes the sum of an arithmetic series where the first term is 1,
    the last term is `n`, and the total count of the terms is `n`. The result is derived
    from the formula `(n * (n + 1)) / 2`, which simplifies to `(n ** 2 + n) / 2`.

    :param n: The upper limit of the sum, representing the last natural number of the
        series to include.
    :return: The sum of the first `n` natural numbers.
    """
    return (n**2 + n) / 2


# %% binary logic
def is_constant_true(expression: Scalar) -> bool:
    """
    Checks whether a scalar expression is the constant truth value.

    :param expression: The scalar expression to test.
    :return: True if the expression is exactly the constant 1, otherwise False.
    """
    return to_sx(expression).is_one()


def is_constant_false(expression: Scalar) -> bool:
    """
    Checks whether a scalar expression is the constant false value.

    :param expression: The scalar expression to test.
    :return: True if the expression is exactly the constant 0, otherwise False.
    """
    return to_sx(expression).is_zero()


def logic_and(*args: ScalarData) -> Scalar:
    """
    Logical conjunction on symbolic scalars.

    :param args: The operands.
    :return: The symbolic result of all operands combined by AND.
    :raises NotEnoughArgumentsError: If no operand is given.
    """
    return _combine_logic(operator.and_, args)


def logic_or(*args: ScalarData) -> Scalar:
    """
    Logical disjunction on symbolic scalars.

    :param args: The operands.
    :return: The symbolic result of all operands combined by OR.
    :raises NotEnoughArgumentsError: If no operand is given.
    """
    return _combine_logic(operator.or_, args)


def _combine_logic(
    logic_operator: Callable[[Scalar, ScalarData], Scalar], args: Sequence[ScalarData]
) -> Scalar:
    """
    :param logic_operator: The two-argument operator to fold the operands with.
    :param args: The operands.
    :return: The operands folded from the left by `logic_operator`.
    :raises NotEnoughArgumentsError: If no operand is given.
    """
    if len(args) < 1:
        raise NotEnoughArgumentsError(
            minimum_number_of_arguments=1, actual_number_of_arguments=len(args)
        )
    result = args[0] if isinstance(args[0], Scalar) else Scalar(args[0])
    for argument in args[1:]:
        result = logic_operator(result, argument)
    return result


def logic_not(expression: ScalarData) -> Scalar:
    """
    Logical negation on a symbolic scalar.

    :param expression: The operand to negate.
    :return: The symbolic result of NOT expression.
    """
    return ~expression


def boolean_expression_to_str(expression: ScalarData) -> str:
    """
    Renders a boolean expression, with every variable quoted by its name. Unlike
    :meth:`Scalar.__str__`, it accepts only boolean expressions.

    :param expression: The expression to render.
    :return: The rendered expression, using ``and``, ``or``, ``not``, ``True`` and
        ``False``.
    :raises CannotConvertToStringError: If `expression` contains anything but those
        operators, variables and the constants true and false.
    """
    casadi_expression = to_sx(expression)
    if casadi_expression.is_symbolic():
        return f'"{casadi_expression}"'
    if casadi_expression.is_constant():
        return _boolean_constant_to_str(expression, float(casadi_expression))
    match casadi_expression.op():
        case ca.OP_AND:
            left = boolean_expression_to_str(casadi_expression.dep(0))
            right = boolean_expression_to_str(casadi_expression.dep(1))
            return f"({left} and {right})"
        case ca.OP_OR:
            left = boolean_expression_to_str(casadi_expression.dep(0))
            right = boolean_expression_to_str(casadi_expression.dep(1))
            return f"({left} or {right})"
        case ca.OP_NOT:
            return f"not {boolean_expression_to_str(casadi_expression.dep(0))}"
        case _:
            raise CannotConvertToStringError(expression=expression)


def _boolean_constant_to_str(expression: ScalarData, value: float) -> str:
    """
    :param expression: The constant expression being rendered, reported if it is
        neither true nor false.
    :param value: The value of that constant.
    :return: ``True`` or ``False``.
    :raises CannotConvertToStringError: If `value` is neither true nor false.
    """
    if value == float(Scalar.const_true()):
        return "True"
    if value == float(Scalar.const_false()):
        return "False"
    raise CannotConvertToStringError(expression=expression)


def logic_any(args: VectorData | MatrixData) -> Scalar:
    """
    Returns True if any element evaluates to True.

    :param args: A vector or matrix of logical scalars.
    :return: A scalar truth value.
    """
    return Scalar.from_casadi_sx(casadi_sx=ca.logic_any(to_sx(args)))


def logic_all(args: GenericVectorOrMatrixType) -> Scalar:
    """
    Returns True if all elements evaluate to True.

    :param args: A vector or matrix of logical scalars.
    :return: A scalar truth value.
    """
    return Scalar.from_casadi_sx(casadi_sx=ca.logic_all(to_sx(args)))


# %% trinary logic


def trinary_logic_not(expression: FloatVariable | Scalar) -> Scalar:
    """
    |   Not ------------------ True    |  False Unknown | Unknown False   |  True.
    """
    return Scalar.from_casadi_sx(casadi_sx=to_sx(1) - to_sx(expression))


def trinary_logic_and(*args: FloatVariable | Scalar) -> Scalar:
    """
    Trinary logic and::

        AND     |  True   | Unknown | False
        --------+---------+---------+-------
        True    | True    | Unknown | False
        Unknown | Unknown | Unknown | False
        False   | False   | False   | False
    """
    if len(args) < 1:
        raise NotEnoughArgumentsError(
            minimum_number_of_arguments=1, actual_number_of_arguments=len(args)
        )
    # if there is any False, return False
    if any(x for x in args if x.is_constant_false()):
        return Scalar.const_false()
    # filter all True
    args = [x for x in args if not x.is_constant_true()]
    if len(args) == 0:
        return Scalar.const_true()
    if len(args) == 1:
        return args[0]
    if len(args) == 2:
        return min(args[0], args[1])
    else:
        return trinary_logic_and(args[0], trinary_logic_and(*args[1:]))


def trinary_logic_or(*args: FloatVariable | Scalar) -> Scalar:
    """
    Trinary logic or::

        OR      |  True   | Unknown | False
        --------+---------+---------+-------
        True    | True    | True    | True
        Unknown | True    | Unknown | Unknown
        False   | True    | Unknown | False
    """
    if len(args) < 1:
        raise NotEnoughArgumentsError(
            minimum_number_of_arguments=1, actual_number_of_arguments=len(args)
        )
    # if there is any True, return True
    if any(x for x in args if x.is_constant_true()):
        return Scalar.const_true()
    # filter all False
    args = [x for x in args if not x.is_constant_false()]
    if len(args) == 0:
        return Scalar.const_false()
    if len(args) == 1:
        return args[0]
    if len(args) == 2:
        return max(args[0], args[1])
    else:
        return trinary_logic_or(args[0], trinary_logic_or(*args[1:]))


# %% ifs


def if_else(
    condition: ScalarData,
    if_result: GenericSymbolicType,
    else_result: GenericSymbolicType,
) -> GenericSymbolicType:
    """
    Creates an expression that represents:
    if condition:
        return if_result
    else:
        return else_result
    """
    return _create_return_type(if_result).from_casadi_sx(
        casadi_sx=_if_else_sx(to_sx(condition), to_sx(if_result), to_sx(else_result))
    )


def _if_else_sx(condition: ca.SX, if_result: ca.SX, else_result: ca.SX) -> ca.SX:
    """
    :param condition: The condition selecting between the results.
    :param if_result: The result while `condition` is not 0.
    :param else_result: The result while `condition` is 0.
    :return: The same expression as ``ca.if_else``, without the cost of resolving its
        overloads.
    """
    return ca.SX.binary(
        ca.OP_ADD,
        ca.SX.binary(ca.OP_IF_ELSE_ZERO, condition, if_result),
        ca.SX.binary(
            ca.OP_IF_ELSE_ZERO, ca.SX.unary(ca.OP_NOT, condition), else_result
        ),
    )


def if_greater(
    a: ScalarData,
    b: ScalarData,
    if_result: GenericSymbolicType,
    else_result: GenericSymbolicType,
) -> GenericSymbolicType:
    """
    Creates an expression that represents:
    if a > b:
        return if_result
    else:
        return else_result
    """
    a = to_sx(a)
    b = to_sx(b)
    return if_else(ca.SX.binary(ca.OP_LT, b, a), if_result, else_result)


def if_less(
    a: ScalarData,
    b: ScalarData,
    if_result: GenericSymbolicType,
    else_result: GenericSymbolicType,
) -> GenericSymbolicType:
    """
    Creates an expression that represents:
    if a < b:
        return if_result
    else:
        return else_result
    """
    a = to_sx(a)
    b = to_sx(b)
    return if_else(ca.SX.binary(ca.OP_LT, a, b), if_result, else_result)


def if_greater_zero(
    condition: ScalarData,
    if_result: GenericSymbolicType,
    else_result: GenericSymbolicType,
) -> GenericSymbolicType:
    """
    Creates an expression that represents:
    if condition > 0:
        return if_result
    else:
        return else_result
    """
    condition = to_sx(condition)
    return if_else(ca.SX.binary(ca.OP_LT, ca.SX(0), condition), if_result, else_result)


def if_greater_eq_zero(
    condition: ScalarData,
    if_result: GenericSymbolicType,
    else_result: GenericSymbolicType,
) -> GenericSymbolicType:
    """
    Creates an expression that represents:
    if condition >= 0:
        return if_result
    else:
        return else_result
    """
    return if_greater_eq(condition, 0, if_result, else_result)


def if_greater_eq(
    a: ScalarData,
    b: ScalarData,
    if_result: GenericSymbolicType,
    else_result: GenericSymbolicType,
) -> GenericSymbolicType:
    """
    Creates an expression that represents:
    if a >= b:
        return if_result
    else:
        return else_result
    """
    a = to_sx(a)
    b = to_sx(b)
    return if_else(ca.SX.binary(ca.OP_LE, b, a), if_result, else_result)


def if_less_eq(
    a: ScalarData,
    b: ScalarData,
    if_result: GenericSymbolicType,
    else_result: GenericSymbolicType,
) -> GenericSymbolicType:
    """
    Creates an expression that represents:
    if a <= b:
        return if_result
    else:
        return else_result
    """
    return if_greater_eq(b, a, if_result, else_result)


def if_eq_zero(
    condition: ScalarData,
    if_result: GenericSymbolicType,
    else_result: GenericSymbolicType,
) -> GenericSymbolicType:
    """
    Creates an expression that represents:
    if condition == 0:
        return if_result
    else:
        return else_result
    """
    return if_else(condition, else_result, if_result)


def if_eq(
    a: ScalarData,
    b: ScalarData,
    if_result: GenericSymbolicType,
    else_result: GenericSymbolicType,
) -> GenericSymbolicType:
    """
    Creates an expression that represents:
    if a == b:
        return if_result
    else:
        return else_result
    """
    a = to_sx(a)
    b = to_sx(b)
    return if_else(ca.SX.binary(ca.OP_EQ, a, b), if_result, else_result)


def if_eq_cases(
    a: ScalarData,
    b_result_cases: Iterable[tuple[ScalarData, GenericSymbolicType]],
    else_result: GenericSymbolicType,
) -> GenericSymbolicType:
    """
    Selects the result of the case whose value equals `a`.

    .. note:: If several cases equal `a`, the last of them is selected.

    :param a: The value compared against every case.
    :param b_result_cases: The (value, result) pairs.
    :param else_result: The result while no case equals `a`.
    :return: The expression selecting between the results.
    """
    a_sx = to_sx(a)
    result_sx = to_sx(else_result)
    for b, b_result in b_result_cases:
        result_sx = _if_else_sx(
            ca.SX.binary(ca.OP_EQ, a_sx, to_sx(b)), to_sx(b_result), result_sx
        )
    return _create_return_type(else_result).from_casadi_sx(casadi_sx=result_sx)


def if_cases(
    cases: Sequence[tuple[ScalarData, GenericSymbolicType]],
    else_result: GenericSymbolicType,
) -> GenericSymbolicType:
    """
    If cases[0][0]:

    return cases[0][1]
    elif cases[1][0]:
        return cases[1][1]
    ...
    else:
        return else_result

    .. warning:: Any guard that is not 0 selects its case, the trinary Unknown included.
        Use :func:`trinary_if_cases` for guards in trinary logic.
    """
    result_sx = to_sx(else_result)
    for guard, result in reversed(cases):
        result_sx = _if_else_sx(to_sx(guard), to_sx(result), result_sx)
    return _create_return_type(else_result).from_casadi_sx(casadi_sx=result_sx)


def trinary_if_cases(
    cases: Sequence[tuple[ScalarData, GenericSymbolicType]],
    else_result: GenericSymbolicType,
) -> GenericSymbolicType:
    """
    Like :func:`if_cases`, for guards in trinary logic: a case is selected only while its
    guard is True, never while it is Unknown.

    :param cases: The (guard, result) pairs; the first guard that is True selects its
        result.
    :param else_result: The result while no guard is True.
    :return: The expression selecting between the results.
    """
    return if_cases(
        cases=[(Scalar(guard).is_true(), result) for guard, result in cases],
        else_result=else_result,
    )


def if_less_eq_cases(
    a: ScalarData,
    b_result_cases: Sequence[tuple[ScalarData, GenericSymbolicType]],
    else_result: GenericSymbolicType,
) -> GenericSymbolicType:
    """
    This only works if b_result_cases is sorted in ascending order.

    if a <= b_result_cases[0][0]:
        return b_result_cases[0][1]
    elif a <= b_result_cases[1][0]:
        return b_result_cases[1][1]
    ...
    else:
        return else_result
    """
    a_sx = to_sx(a)
    result_sx = to_sx(else_result)
    for b, b_result in reversed(b_result_cases):
        result_sx = _if_else_sx(
            ca.SX.binary(ca.OP_LE, a_sx, to_sx(b)), to_sx(b_result), result_sx
        )
    return _create_return_type(else_result).from_casadi_sx(casadi_sx=result_sx)


def substitution_cache(method):
    """
    This decorator allows you to speed up complex symbolic math operations.

    The operator computes the expression once with variables and stores it in a cache.
    On subsequent calls, the cached expression is used and the args are substituted into
    the variables, avoiding rebuilding of the computation graph.
    """
    cache = method.__substitution_cache__ = {}

    def _variables_from_kwargs(
        variable_kwargs: dict[str, SymbolicMathType],
    ) -> list[FloatVariable | Scalar]:
        """
        Extracts the variables from SymbolicMathType kwargs.
        """
        return [
            item
            for arg in variable_kwargs.values()
            if isinstance(arg, SymbolicMathType)
            for item in arg.flatten()
        ]

    def _create_placeholder_kwargs(
        bound_arguments: BoundArguments,
    ) -> dict[str, Any]:
        """
        This function creates placeholder kwargs for the given bound arguments by
        replacing all SymbolicMathType variables with placeholder float variables.

        :param bound_arguments: The bound arguments to create placeholder kwargs for.
        :return: The placeholder kwargs.
        """
        variable_kwargs = {}
        for name, arg in bound_arguments.arguments.items():
            match arg:
                case Scalar():
                    variable_kwargs[name] = FloatVariable(name=name)
                case SymbolicMathType():
                    variable_kwargs[name] = Matrix.create_filled_with_variables(
                        shape=arg.shape, name=name
                    )
                case _:
                    variable_kwargs[name] = arg

        return variable_kwargs

    @wraps(method)
    def wrapper(*args, **kwargs):
        signature = inspect.signature(method)
        bound_arguments = signature.bind(*args, **kwargs)
        bound_arguments.apply_defaults()
        cache_key = (
            tuple(
                arg
                for arg in bound_arguments.arguments.values()
                if not isinstance(arg, SymbolicMathType)
            ),
        )
        if not cache_key in cache:
            variable_kwargs = _create_placeholder_kwargs(bound_arguments)
            result = method(**variable_kwargs)

            variables = _variables_from_kwargs(variable_kwargs)
            cache[cache_key] = (result, variables)

        expression, variables = cache[cache_key]
        substitutions = _variables_from_kwargs(bound_arguments.arguments)
        if isinstance(expression, tuple):
            return (
                expr.substitute(old_variables=variables, new_variables=substitutions)
                for expr in expression
            )
        return expression.substitute(
            old_variables=variables, new_variables=substitutions
        )

    return wrapper


# %% type hints

NumericalScalar = bool | int | np.int64 | float | np.float64 | IntEnum
NumericalVector = np.ndarray | Iterable[NumericalScalar]
NumericalMatrix = np.ndarray | Iterable[Iterable[NumericalScalar]]

SymbolicScalar = FloatVariable | Scalar

SparseData = sp.spmatrix | sp.sparray
ScalarData = NumericalScalar | SymbolicScalar
VectorData = NumericalVector | Vector | Iterable[ScalarData]
MatrixData = NumericalMatrix | Matrix | SparseData

GenericSymbolicType = TypeVar(
    "GenericSymbolicType",
    bound=SymbolicMathType,
)

GenericVectorOrMatrixType = TypeVar(
    "GenericVectorOrMatrixType",
    Vector,
    Matrix,
)
