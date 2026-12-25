"""Translation of ground unified-planning expressions to other libraries.

:class:`ArithmeticConverter` is a unified-planning ``DagWalker``: the walker
does the traversal, dispatch and memoisation, and the arithmetic is written
with Python operators so the same code produces sympy and z3 terms.
Subclasses say what a fluent and a number become and add the operators
their target supports.
"""

from __future__ import annotations

import operator
from fractions import Fraction
from functools import reduce
from typing import Any

from unified_planning.model import FNode
from unified_planning.model.operators import OperatorKind
from unified_planning.model.walkers import DagWalker
from unified_planning.model.walkers.generic import handles

from .errors import UnsupportedFeatureError


class ArithmeticConverter(DagWalker):
    """Converts numeric expressions; keyword arguments of ``walk`` are context."""

    def _get_key(self, expression: FNode, **kwargs: Any):
        return (expression, *kwargs.values())

    def _get_children(self, expression: FNode):
        # the arguments of a ground fluent are objects, not subexpressions
        return () if expression.is_fluent_exp() else expression.args

    def fluent(self, expression: FNode, **kwargs: Any) -> Any:
        raise NotImplementedError

    def number(self, value: Fraction) -> Any:
        raise NotImplementedError

    def convert(self, expression: FNode, **context: Any) -> Any:
        """Translate ``expression``; operators without a ``walk_`` method are unsupported."""
        try:
            return self.walk(expression, **context)
        except NotImplementedError:
            self.stack.clear()
            raise UnsupportedFeatureError(f"unsupported expression {expression}") from None

    def walk_fluent_exp(self, expression: FNode, args: list, **kwargs: Any) -> Any:
        return self.fluent(expression, **kwargs)

    @handles(OperatorKind.INT_CONSTANT, OperatorKind.REAL_CONSTANT)
    def walk_number(self, expression: FNode, args: list, **kwargs: Any) -> Any:
        return self.number(Fraction(expression.constant_value()))

    def walk_plus(self, expression: FNode, args: list, **kwargs: Any) -> Any:
        return reduce(operator.add, args)

    def walk_minus(self, expression: FNode, args: list, **kwargs: Any) -> Any:
        return args[0] - args[1]

    def walk_times(self, expression: FNode, args: list, **kwargs: Any) -> Any:
        return reduce(operator.mul, args)

    def walk_div(self, expression: FNode, args: list, **kwargs: Any) -> Any:
        return args[0] / args[1]
