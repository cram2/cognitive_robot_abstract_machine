"""
The exceptions of krrood's core, and the base class every krrood exception is a dataclass of.
"""

from __future__ import annotations

import ast
import types
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, fields
from functools import partial
from typing_extensions import TYPE_CHECKING, Any, Callable

from krrood.patterns.dataclass_field_descriptor import (
    DataclassFieldDescriptor,
    DataclassFieldDescriptorOwner,
)

if TYPE_CHECKING:
    from krrood.units import Quantity


@dataclass(kw_only=True)
class CanBehaveLikeDataclassException(ABC):
    """
    A mixin that indicates the class is an exception or can be treated as one.
    """

    @abstractmethod
    def error_message(self) -> str:
        """
        :return: A human-readable description of what went wrong.
        """

    @abstractmethod
    def suggest_correction(self) -> str:
        """
        :return: Advice on how to fix the error, or an empty string if there is no specific advice.
        """


# %% exception chaining


@dataclass(kw_only=True, eq=False)
class CauseLink(DataclassFieldDescriptor):
    """
    The link to the exception that an exception was raised from with ``raise ... from``.

    .. note:: Writing the cause also suppresses the context in tracebacks, so writing the
        cause the exception already has does nothing.
    """

    def read(self, *, instance: BaseException) -> BaseException | None:
        return instance.__cause__

    def write(self, *, instance: BaseException, value: BaseException | None) -> None:
        if value is instance.__cause__:
            return
        instance.__cause__ = value


@dataclass(kw_only=True, eq=False)
class ContextLink(DataclassFieldDescriptor):
    """
    The link to the exception that was being handled when an exception was raised,
    recorded whether or not ``raise ... from`` was used.
    """

    def read(self, *, instance: BaseException) -> BaseException | None:
        return instance.__context__

    def write(self, *, instance: BaseException, value: BaseException | None) -> None:
        instance.__context__ = value


# %% dataclass exceptions


@dataclass(kw_only=True)
class DataclassException(
    Exception, CanBehaveLikeDataclassException, DataclassFieldDescriptorOwner, ABC
):
    """
    A base exception class for dataclass-based exceptions.
    Subclasses implement error_message() and suggest_correction(); both are evaluated at
    construction time and composed into the actual exception message (the args passed to
    Exception). A non-empty suggest_correction() is rendered as a trailing "Suggestion: ..." line.
    Subclasses that override __post_init__ must call super().__post_init__() at the end.
    """

    print_stack_trace: bool = field(default=True, kw_only=True)
    """
    Whether the stack trace of this exception should be printed when it is handled.
    """

    raised_from: Exception | None = field(default=None, kw_only=True)
    """
    The exception this one was raised from with ``raise ... from``, if any.
    """

    raised_while_handling: Exception | None = field(default=None, kw_only=True)
    """
    The exception that was being handled when this one was raised, if any.
    """

    def __post_init__(self):
        # BaseException.__new__ bypasses the usual ABC instantiation check, so enforce it here.
        if getattr(type(self), "__abstractmethods__", None):
            raise TypeError(
                f"Can't instantiate abstract class {type(self).__name__} without an implementation of "
                f"{', '.join(sorted(type(self).__abstractmethods__))}."
            )
        message = self.error_message()
        correction = self.suggest_correction()
        if correction:
            message = f"{message}\nSuggestion: {correction}"
        super().__init__(message)

    def __str__(self) -> str:
        # Stdlib mixins like KeyError override __str__ to repr their args; always render the
        # plain message that __post_init__ baked into the args.
        return Exception.__str__(self)

    def __reduce__(self) -> tuple[Callable[[], DataclassException], tuple[()]]:
        """
        Pickle as a call of the class with the value of every field it is constructed
        from; the traceback is not kept.
        """
        return (
            partial(
                type(self),
                **{
                    dataclass_field.name: getattr(self, dataclass_field.name)
                    for dataclass_field in fields(self)
                    if dataclass_field.init
                },
            ),
            (),
        )


DataclassException.raised_from = CauseLink()
DataclassException.raised_while_handling = ContextLink()


@dataclass(kw_only=True)
class DomainModellingSkillIssue(DataclassException, ABC):
    """
    The base of the errors that report a mistake in how the classes of a domain are
    modelled, such as two roles of one entity declaring the same field, rather than in
    how they are used.
    """


@dataclass(kw_only=True)
class InputError(DataclassException, ABC):
    """
    Raised when there is an error with user input.
    """


@dataclass(kw_only=True)
class MismatchingNumberOfGenericParametersAndResolvedTypes(DataclassException):
    """
    Raised when the number of generic parameters does not match the number of resolved types.
    """

    affected_class: type
    """
    The class that has the generic parameters.
    """

    parameters: list[type]
    """
    The generic parameters of the class.
    """

    resolved_types: tuple[type, ...]
    """
    The resolved types for the generic parameters.
    """

    def error_message(self) -> str:
        return (
            f"The number of generic type parameters in {self.affected_class.__name__} "
            f"({len(self.parameters)}) does not match the number of "
            f"provided arguments ({len(self.resolved_types)})."
            f"Parameters: {self.parameters}, resolved_types: {self.resolved_types}"
        )

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class UnboundGenericParameter(DataclassException):
    """
    Raised when a generic type parameter is read back from a class that binds it to no
    concrete type.
    """

    affected_class: type
    """
    The class the parameter was read from.
    """

    parameter: Any
    """
    The type parameter that is left unbound.
    """

    def error_message(self) -> str:
        return f"{self.affected_class.__name__} binds {self.parameter} to no concrete type."

    def suggest_correction(self) -> str:
        return (
            f"Bind it in a subclass, for example "
            f"class Concrete({self.affected_class.__name__}[SomeType])."
        )


@dataclass(kw_only=True)
class ModuleNotFoundForConvertingImportsToAbsolute(InputError):
    """
    Raised when the current module is not given and/or not found for relative import conversion.
    """

    path: str | None = field(kw_only=True, default=None)
    """
    The path to the file that contains the relative import.
    """
    source_code: str | None = field(kw_only=True, default=None)
    """
    The source code of the file that contains the relative import.
    """

    def error_message(self) -> str:
        return (
            f"Current module is required for relative import conversion, path: {self.path},"
            f" source code: {self.source_code}."
        )

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class NoSourceDataToParseImportsFrom(InputError):
    """
    Raised when there is no source data given to parse imports from.
    """

    module: types.ModuleType | None = None
    """
    The module to parse imports from.
    """
    file_path: str | None = None
    """
    The file path to the module to parse imports from.
    """
    ast_tree: ast.AST | None = None
    """
    The AST tree to parse imports from.
    """

    def error_message(self) -> str:
        return (
            f"No source data provided for import parsing, at least one of module, file_path, ast_tree should be give. "
            f"Instead got, module: {self.module},"
            f" file_path: {self.file_path}, ast_tree: {self.ast_tree}"
        )

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class NoModuleSourceProvided(InputError):
    """
    Raised when there is no source module data given to parse imports from.
    """

    imported_module_path: str | None = None
    """
    The file path to the module to parse imports from.
    """
    module_name: str | None = None
    """
    The module to parse imports from.
    """

    def error_message(self) -> str:
        return (
            f"No source module data provided for import parsing, at least one of imported_module_path, module_name should be given. "
            f"Instead got, imported_module_path: {self.imported_module_path}, module_name: {self.module_name}"
        )

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class NoDefaultValueFound(DataclassException):
    """
    Raised when no default value for a given field in a dataclass is found.
    """

    clazz: type
    """
    The class where the field is defined.
    """
    field_name: str
    """
    The name of the field for which no default value was found.
    """

    def error_message(self) -> str:
        return f"No default value for field '{self.field_name}' in class '{self.clazz.__name__}'"

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class PackageNameNotFoundError(DataclassException):
    """
    Raised when a package name is not found in a given path.
    """

    package_name: str
    """
    The package name that was not found.
    """
    path: str
    """
    The path where the package name was not found.
    """

    def error_message(self) -> str:
        return f"Could not find {self.package_name} in {self.path}"

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class PathMissingRequiredPartsError(DataclassException):
    """
    Raised when a path does not contain all required parts.
    """

    required_parts: list[str]
    """
    The required parts that were missing from the path.
    """

    path: str
    """
    The path that was missing required parts.
    """

    def error_message(self) -> str:
        return f"Path '{self.path}' is missing required parts: {', '.join(self.required_parts)}"

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class SubprocessExecutionError(DataclassException):
    """
    Raised when a subprocess execution fails.
    """

    command: str
    """
    The command that was executed.
    """
    return_code: int
    """
    The return code of the subprocess.
    """
    stdout: str
    """
    The standard output of the subprocess.
    """
    stderr: str
    """
    The standard error of the subprocess.
    """

    def error_message(self) -> str:
        return (
            f"Command '{self.command}' failed with code {self.return_code}\nSTDOUT:\n{self.stdout}\nSTDERR:"
            f"\n{self.stderr}"
        )

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class SourceDataNotProvided(InputError):
    """
    Raised when no source data is provided.
    """

    file_path: str | None = None
    """
    The file path that was missing source data.
    """
    tree: ast.AST | None = None
    """
    The AST tree that was missing source data.
    """
    source_code: str | None = None
    """
    The source code that was missing.
    """

    def error_message(self) -> str:
        return (
            f"Either file_path, tree, or source must be provided, got file_path: {self.file_path},"
            f" tree: {self.tree}, source_code: {self.source_code}"
        )

    def suggest_correction(self) -> str:
        return ""


# %% quantities


@dataclass(kw_only=True)
class MathOperationOnDifferentQuantityTypes(DataclassException):
    """
    Raised when amounts of two different quantities are added, subtracted or divided,
    such as an amount of data and a length.
    """

    first: Quantity
    """
    The amount the operation was asked of.
    """

    second: Quantity
    """
    The amount of the other quantity.
    """

    def error_message(self) -> str:
        return (
            f"{type(self.first).__name__} and {type(self.second).__name__} are "
            f"different quantities."
        )

    def suggest_correction(self) -> str:
        return "Convert one amount into the other's quantity first."
