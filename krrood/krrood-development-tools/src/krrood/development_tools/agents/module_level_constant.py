"""
Finds constants declared at module level.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from typing_extensions import Iterator, override

from krrood.development_tools.agents.checker import CodeRuleChecker, CodeRuleViolation

# %% what has to be declared at module level


class TypeDeclaration(StrEnum):
    """
    The names from ``typing`` whose use shows that a module declares a type, which has
    to happen at module level, instead of a constant.
    """

    TYPE_VARIABLE = "TypeVar"
    """
    Makes a type variable.
    """

    TYPE_VARIABLE_TUPLE = "TypeVarTuple"
    """
    Makes a type variable standing for several types.
    """

    PARAMETER_SPECIFICATION = "ParamSpec"
    """
    Makes a type variable standing for a callable's parameters.
    """

    NEW_TYPE = "NewType"
    """
    Makes a type distinct from the one it is based on.
    """

    TYPE_ALIAS = "TypeAlias"
    """
    Annotates another name of a type.
    """

    @classmethod
    def declares_type(cls, *, statement: ast.Assign | ast.AnnAssign) -> bool:
        """
        :param statement: An assignment.
        :return: Whether what it assigns is a type.
        """
        if isinstance(statement, ast.AnnAssign) and cls.is_named_by(
            expression=statement.annotation
        ):
            return True
        return isinstance(statement.value, ast.Call) and cls.is_named_by(
            expression=statement.value.func
        )

    @classmethod
    def is_named_by(cls, *, expression: ast.expr) -> bool:
        """
        :param expression: An expression.
        :return: Whether it is one of the names, on its own or after its module's.
        """
        name = ast.unparse(expression).rpartition(".")[2]
        return name in {declaration.value for declaration in cls}


# %% the check


@dataclass(kw_only=True, frozen=True)
class ModuleLevelConstantChecker(CodeRuleChecker):
    """
    Finds every assignment at module level to a name in capitals, the way constants are
    named, except those declaring a type as :class:`TypeDeclaration` lists them.
    """

    @override
    def violations(self, *, path: Path) -> Iterator[CodeRuleViolation]:
        module = ast.parse(path.read_text(encoding="utf-8"))
        for statement in self.module_level_statements(module=module):
            if not isinstance(statement, ast.Assign | ast.AnnAssign):
                continue
            names = self.constant_names(statement=statement)
            if not names or TypeDeclaration.declares_type(statement=statement):
                continue
            listed = ", ".join(f"`{name}`" for name in names)
            yield CodeRuleViolation(
                path=path,
                first_line=statement.lineno,
                last_line=statement.end_lineno,
                description=f"{listed} declared at module level; make it an enum member, "
                f"a class property, a field or a parameter",
            )

    @staticmethod
    def module_level_statements(*, module: ast.Module) -> Iterator[ast.stmt]:
        """
        :param module: A module's syntax tree.
        :return: The statements whose names the module binds, those in the branches of
            its conditions, loops and other blocks included, top to bottom.
        """
        pending: list[ast.AST] = [module]
        while pending:
            node = pending.pop()
            if isinstance(node, ast.stmt):
                yield node
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                continue
            pending.extend(
                child
                for child in reversed(list(ast.iter_child_nodes(node)))
                if not isinstance(child, ast.expr)
            )

    @staticmethod
    def constant_names(*, statement: ast.Assign | ast.AnnAssign) -> list[str]:
        """
        :param statement: An assignment.
        :return: The names in capitals it assigns to.
        """
        targets = (
            statement.targets
            if isinstance(statement, ast.Assign)
            else [statement.target]
        )
        return [
            node.id
            for target in targets
            for node in ast.walk(target)
            if isinstance(node, ast.Name)
            and isinstance(node.ctx, ast.Store)
            and node.id.isupper()
        ]
