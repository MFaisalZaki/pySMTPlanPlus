"""What can ever happen in a ground problem, and what never changes.

This is the relaxation behind planning graphs (Blum and Furst, *Fast Planning
Through Planning Graph Analysis*, 1997; Hoffmann and Nebel, *The FF Planning
System*, 2001): a fluent never loses a value it has had, so an operator whose
conditions are not even possible then can never apply. Numbers are taken
coarsely: once something may change one, it may have any value.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import fields, replace
from typing import TYPE_CHECKING

from unified_planning.model import FNode, Problem

if TYPE_CHECKING:
    from .grounding import (
        GroundAction,
        GroundDurativeAction,
        GroundEffect,
        GroundOperator,
        GroundTIL,
    )

ANY = frozenset((True, False))


class Reachability:
    """The values that the fluents of a problem can have, and what follows from them."""

    def __init__(
        self,
        problem: Problem,
        instantaneous: list[GroundAction],
        durative: list[GroundDurativeAction],
        tils: list[GroundTIL],
    ):
        self._problem = problem
        self._fluents = problem.environment.free_vars_extractor.get
        self._changed: dict[FNode, frozenset[bool]] = {}
        """The values so far of the fluents that something may change; of a number, ``ANY``."""
        self._never: set[int] = set()
        self._at_first: dict[FNode, FNode] = {}

        for til in tils:
            self._apply(til.effects)
        # the parts of the operators still to come: conditions and effects
        waiting = [([*op.preconditions], op.effects) for op in instantaneous]
        for op in durative:
            start = [*op.start_conditions, *op.overall_conditions]
            waiting.append((start, [*op.start_effects, *op.continuous_effects]))
            waiting.append(([*start, *op.end_conditions], op.end_effects))
        before = None
        while before != self._changed:
            before = dict(self._changed)
            for conditions, effects in waiting:
                if self._possible(conditions):
                    self._apply(effects)
        for op in instantaneous:
            if not self._possible(op.preconditions):
                self._never.add(op.id)
        for op in durative:
            conditions = [*op.start_conditions, *op.overall_conditions, *op.end_conditions]
            if not self._possible(conditions):
                self._never.add(op.id)

    def applicable(self, op: GroundOperator) -> bool:
        """Whether some plan may have the operator."""
        return op.id not in self._never

    # -- values ------------------------------------------------------------

    def _possible(self, conditions: Iterable[FNode]) -> bool:
        return all(True in self._values(c) for c in conditions)

    def _apply(self, effects: Iterable[GroundEffect]) -> None:
        for e in effects:
            if self._changed.get(e.fluent) != ANY and True in self._values(e.condition):
                value = self._values(e.fluent) | {e.is_add} if e.is_boolean else ANY
                self._changed[e.fluent] = value

    def _values(self, condition: FNode) -> frozenset[bool]:
        """The truth values that a condition can have."""
        if condition.is_bool_constant():
            return frozenset((condition.is_true(),))
        if condition.is_fluent_exp():
            if condition in self._changed:
                return self._changed[condition]
            return frozenset((self._initially(condition).is_true(),))
        if condition.is_not():
            return frozenset(not v for v in self._values(condition.arg(0)))
        if condition.is_and() or condition.is_or():
            # a conjunction is false if one part is, a disjunction true if one is
            decisive = condition.is_or()
            parts = [self._values(arg) for arg in condition.args]
            values = set()
            if any(decisive in part for part in parts):
                values.add(decisive)
            if all((not decisive) in part for part in parts):
                values.add(not decisive)
            return frozenset(values)
        fluents = self._fluents(condition)
        if any(f in self._changed or self._initially(f) is None for f in fluents):
            return ANY
        value = self._initially(condition)
        return frozenset((value.is_true(),)) if value.is_bool_constant() else ANY

    def _initially(self, expr: FNode) -> FNode | None:
        if expr.is_fluent_exp():
            return self._problem.initial_value(expr)
        if expr not in self._at_first:
            values = {f: self._problem.initial_value(f) for f in self._fluents(expr)}
            self._at_first[expr] = expr.substitute(values).simplify()
        return self._at_first[expr]

    # -- what never changes --------------------------------------------------

    def _constant(self, fluent: FNode) -> bool:
        if fluent in self._changed:
            return len(self._changed[fluent]) == 1
        return self._initially(fluent) is not None

    def fold(self, expr: FNode) -> FNode:
        """The expression with the fluents that never change replaced by their values."""
        values = {f: self._initially(f) for f in self._fluents(expr) if self._constant(f)}
        return expr.substitute(values).simplify() if values else expr

    def conditions(self, conditions: Iterable[FNode]) -> list[FNode]:
        """The conditions, folded, but those that always hold."""
        return [c for c in map(self.fold, conditions) if not c.is_true()]

    def effects(self, effects: Iterable[GroundEffect]) -> list[GroundEffect]:
        """The effects, folded, but those that change nothing."""
        folded = [
            replace(e, value=self.fold(e.value), condition=self.fold(e.condition))
            for e in effects
            if not (e.is_boolean and self._constant(e.fluent))
        ]
        return [e for e in folded if not e.condition.is_false()]

    def folded(self, op: GroundOperator) -> GroundOperator:
        """The operator with its conditions, effects and duration folded."""
        new = {}
        for part in fields(op):
            value = getattr(op, part.name)
            if part.name.endswith("conditions"):
                new[part.name] = self.conditions(value)
            elif part.name.endswith("effects"):
                new[part.name] = self.effects(value)
            elif isinstance(value, FNode):  # a bound of the duration
                new[part.name] = self.fold(value)
        return replace(op, **new)
