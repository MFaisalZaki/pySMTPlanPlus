"""Symbolic integration of continuous change (the "Algebraist" of SMTPlan).

The original uses the Piranha computer algebra system; this port uses sympy.

For every numeric fluent ``f`` with continuous effects we compute, for each
combination of running operators that affect ``f``, a polynomial in the
interval length ``t`` giving the value of ``f`` at the end of the interval in
terms of the fluent values at its start.  Continuous effects may refer to
other fluents; those are substituted by their own flows (which is why the
result is a case split over the operators of the dependencies as well).  As
in the original, the dependency graph must be acyclic: dynamics like
``dx/dt = x`` are not polynomial in time and are rejected.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from graphlib import CycleError, TopologicalSorter
from types import MappingProxyType

import sympy
from unified_planning.model import EffectKind, FNode

from .errors import AlgebraError
from .expressions import ArithmeticConverter
from .grounding import GroundProblem


@dataclass(frozen=True)
class Flow:
    """Value of a fluent after an interval of length ``t``.

    ``condition`` maps operator ids to whether the operator must be running
    (``True``) or not running (``False``) during the interval for this flow
    to apply.  ``polynomial`` is a sympy expression over the symbol ``t`` and
    the fluent symbols of the algebraist (values at the interval start).
    """

    condition: Mapping[int, bool]
    polynomial: sympy.Expr


def _merge(a: Mapping[int, bool], b: Mapping[int, bool]) -> dict[int, bool] | None:
    merged = dict(a)
    for op, value in b.items():
        if merged.setdefault(op, value) != value:
            return None
    return merged


class _SympyConverter(ArithmeticConverter):
    """Numeric unified-planning expressions as sympy expressions over fluent symbols."""

    def __init__(self, symbols: dict[FNode, sympy.Symbol]):
        super().__init__()
        self._symbols = symbols

    def fluent(self, expression: FNode) -> sympy.Symbol:
        try:
            return self._symbols[expression]
        except KeyError:
            raise AlgebraError(f"{expression} is not a numeric fluent") from None

    def number(self, value: Fraction) -> sympy.Rational:
        return sympy.Rational(value.numerator, value.denominator)


class Algebraist:
    """Computes the polynomial flows of every numeric fluent."""

    def __init__(self, ground: GroundProblem):
        self.ground = ground
        self.t = sympy.Symbol("t")
        self.symbols: list[sympy.Symbol] = [
            sympy.Symbol(f"f{i}") for i in range(len(ground.functions))
        ]
        self._symbol_to_fid = {s: i for i, s in enumerate(self.symbols)}
        self.contributions: dict[int, dict[int, sympy.Expr]] = {}
        self.flows: dict[int, list[Flow]] = {}
        self.indicators: dict[int, sympy.Symbol] = {}
        self._indicator_to_op: dict[sympy.Symbol, int] = {}
        self.sum_flows: dict[int, sympy.Expr] = {}
        self._slopes: dict[tuple[FNode, FNode], list[sympy.Expr]] = {}
        self._converter = _SympyConverter(dict(zip(ground.functions, self.symbols, strict=True)))
        self._collect()
        self._integrate_all()

    # -- translation -----------------------------------------------------

    def to_sympy(self, expr: FNode) -> sympy.Expr:
        """Translate a ground numeric expression to sympy."""
        return self._converter.convert(expr)

    def fluent_id(self, symbol: sympy.Symbol) -> int:
        return self._symbol_to_fid[symbol]

    def is_indicator(self, symbol: sympy.Symbol) -> bool:
        return symbol in self._indicator_to_op

    def operator_id(self, symbol: sympy.Symbol) -> int:
        return self._indicator_to_op[symbol]

    def contributors(self, fid: int) -> list[int]:
        """Ids of the operators with a continuous effect on fluent ``fid``."""
        return sorted(self.contributions.get(fid, {}))

    def has_flows(self, fid: int) -> bool:
        return bool(self.contributions.get(fid))

    def slopes(self, lhs: FNode, rhs: FNode) -> list[sympy.Expr]:
        """The derivatives of ``lhs - rhs`` in time, until they are constant.

        None if the difference is at most linear in time (or not a polynomial,
        in which case its value at two instants is all there is to go by).
        Guarded flows, like ``sum_flows``.
        """
        if (lhs, rhs) not in self._slopes:
            difference = self.to_sympy(lhs) - self.to_sympy(rhs)
            difference = self._clamp_indicators(
                difference.subs(
                    {self.symbols[fid]: flow for fid, flow in self.sum_flows.items()},
                    simultaneous=True,
                )
            )
            found: list[sympy.Expr] = []
            if difference.is_polynomial(self.t):
                degree = sympy.Poly(difference, self.t).degree()
                for _ in range(degree - 1):
                    difference = sympy.diff(difference, self.t)
                    found.append(difference)
            self._slopes[lhs, rhs] = found
        return self._slopes[lhs, rhs]

    # -- collection ------------------------------------------------------

    def _collect(self) -> None:
        for op in itertools.chain(self.ground.durative_actions, self.ground.processes):
            for effect in op.continuous_effects:
                fid = self.ground.function_index[effect.fluent]
                derivative = self.to_sympy(effect.value)
                if effect.kind == EffectKind.CONTINUOUS_DECREASE:
                    derivative = -derivative
                elif effect.kind != EffectKind.CONTINUOUS_INCREASE:
                    raise AlgebraError(f"unexpected continuous effect kind {effect.kind}")
                by_op = self.contributions.setdefault(fid, {})
                by_op[op.id] = by_op.get(op.id, sympy.Integer(0)) + derivative
                if op.id not in self.indicators:
                    indicator = sympy.Symbol(f"c{op.id}")
                    self.indicators[op.id] = indicator
                    self._indicator_to_op[indicator] = op.id

    # -- integration -----------------------------------------------------

    def _dependencies(self, fid: int) -> set[int]:
        deps: set[int] = set()
        for derivative in self.contributions.get(fid, {}).values():
            for symbol in derivative.free_symbols:
                if symbol is self.t:
                    continue
                dep = self._symbol_to_fid[symbol]
                if self.has_flows(dep):
                    deps.add(dep)
        return deps

    def _topological_order(self) -> list[int]:
        """The fluents with flows, each after the fluents its derivative depends on."""
        graph = {fid: self._dependencies(fid) for fid in sorted(self.contributions)}
        try:
            return list(TopologicalSorter(graph).static_order())
        except CycleError as exc:
            names = " -> ".join(str(self.ground.functions[i]) for i in reversed(exc.args[1]))
            raise AlgebraError(
                "continuous change is not polynomial in time because of the cyclic "
                f"dependency {names}; SMTPlan only supports polynomial dynamics"
            ) from None

    def _integrate_all(self) -> None:
        for fid in self._topological_order():
            self.flows[fid] = self._integrate(fid)
            self.sum_flows[fid] = self._integrate_sum(fid)

    def _clamp_indicators(self, expr: sympy.Expr) -> sympy.Expr:
        """Indicators are 0/1 valued, so ``c**k`` is ``c``."""
        expr = sympy.expand(expr)
        expr = expr.replace(
            lambda e: e.is_Pow and e.base in self._indicator_to_op and e.exp.is_Integer,
            lambda e: e.base,
        )
        return sympy.expand(expr)

    def _integrate_sum(self, fid: int) -> sympy.Expr:
        """Value of the fluent after an interval as a sum of guarded terms.

        Every operator ``op`` with a continuous effect on the fluent gets a 0/1
        indicator ``c_op`` (1 when it is running).  The derivative is the sum
        of the indicators times the contributions, with dependencies replaced
        by their own guarded flows, so the integral is one polynomial whose
        monomials in the indicators say which operators must be running.
        """
        derivative = sympy.Integer(0)
        for op, contribution in self.contributions[fid].items():
            expr = contribution
            for symbol in sorted(contribution.free_symbols, key=str):
                if symbol is self.t or symbol in self._indicator_to_op:
                    continue
                dep = self._symbol_to_fid[symbol]
                if self.has_flows(dep):
                    expr = expr.subs(symbol, self.sum_flows[dep])
            derivative += self.indicators[op] * expr
        derivative = self._clamp_indicators(derivative)
        if not derivative.is_polynomial(self.t):
            raise AlgebraError(
                f"the derivative of {self.ground.functions[fid]} is not polynomial "
                f"in time: {derivative}"
            )
        integral = sympy.integrate(derivative, self.t)
        return self._clamp_indicators(self.symbols[fid] + integral)

    def _integrate(self, fid: int) -> list[Flow]:
        contributions = self.contributions[fid]
        operators = sorted(contributions)
        flows: list[Flow] = []
        for size in range(1, len(operators) + 1):
            for running in itertools.combinations(operators, size):
                condition = {op: (op in running) for op in operators}
                derivative = sympy.Add(*(contributions[op] for op in running))
                for case_condition, case_derivative in self._expand_dependencies(
                    condition, derivative
                ):
                    if not case_derivative.is_polynomial(self.t):
                        raise AlgebraError(
                            f"the derivative of {self.ground.functions[fid]} is not polynomial "
                            f"in time: {case_derivative}"
                        )
                    integral = sympy.integrate(case_derivative, self.t)
                    polynomial = sympy.expand(self.symbols[fid] + integral)
                    flows.append(Flow(MappingProxyType(case_condition), polynomial))
        return flows

    def _expand_dependencies(
        self, condition: dict[int, bool], derivative: sympy.Expr
    ) -> list[tuple[dict[int, bool], sympy.Expr]]:
        """Substitute the flows of every fluent the derivative depends on."""
        cases = [(condition, derivative)]
        dependencies = sorted(
            self._symbol_to_fid[s]
            for s in derivative.free_symbols
            if s is not self.t and self.has_flows(self._symbol_to_fid[s])
        )
        for dep in dependencies:
            symbol = self.symbols[dep]
            constant = {op: False for op in self.contributors(dep)}
            expanded: list[tuple[dict[int, bool], sympy.Expr]] = []
            for cond, expr in cases:
                merged = _merge(cond, constant)
                if merged is not None:
                    expanded.append((merged, expr))
                for flow in self.flows[dep]:
                    merged = _merge(cond, flow.condition)
                    if merged is not None:
                        expanded.append((merged, expr.subs(symbol, flow.polynomial)))
            cases = expanded
        return cases


def polynomial_terms(expr: sympy.Expr) -> list[tuple[Fraction, dict[sympy.Symbol, int]]]:
    """The (coefficient, {symbol: exponent}) terms of a polynomial with rational coefficients."""
    try:
        poly = sympy.Poly(expr, domain="QQ")
    except sympy.PolynomialError as exc:
        raise AlgebraError(f"cannot translate {expr}: {exc}") from exc
    return [
        (Fraction(coeff), {s: e for s, e in zip(poly.gens, exponents, strict=True) if e})
        for exponents, coeff in poly.terms()
    ]
