"""The encoding made by the C++ core of RanTanPlan, which is in ``pysmtplan/rantanplan``.

RanTanPlan grounds the problem, removes the actions that can never apply and
writes the formula; its :class:`~pysmtplan.rantanplan.encoding.Encoding` hands that over as
z3 expressions, one happening after another. :class:`CppEncoder` gives them the
interface of :class:`~pysmtplan.encoder.HappeningEncoder`, so the search, side
constraints and enumeration are the same whichever made the encoding.

What a happening is differs a little in problems with continuous time; see
"Two engines" in the README.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterator
from dataclasses import dataclass
from fractions import Fraction

import z3
from unified_planning.exceptions import UPException, UPValueError
from unified_planning.model import DurativeAction, Fluent, FNode, Problem
from unified_planning.model.fluent import get_all_fluent_exp

from .encoder import Encoder, model_value
from .errors import UnsupportedFeatureError
from .grounding import GroundOperator, define_missing_values
from .options import PlannerOptions


class CppEngineError(UnsupportedFeatureError):
    """The C++ engine cannot plan for this problem with these options."""


@dataclass
class CppGroundProblem:
    """The ground problem as the C++ engine has it.

    Only what can change is here: an action that can never apply is not among
    the actions, nor is a fluent that no such action changes among the literals
    and functions.
    """

    problem: Problem
    literals: list[FNode]
    functions: list[FNode]
    literal_index: dict[FNode, int]
    function_index: dict[FNode, int]
    actions: list[GroundOperator]
    durative_actions: list[GroundOperator]

    @property
    def plan_operators(self) -> Iterator[GroundOperator]:
        yield from self.actions
        yield from self.durative_actions


def _false_by_default(problem: Problem) -> None:
    """State what is true at first: RanTanPlan takes what is not stated as false."""
    em = problem.environment.expression_manager
    for fluent in problem.fluents:
        default = problem.fluents_defaults.get(fluent)
        if fluent.type.is_bool_type() and default is not None and default.is_true():
            for ground in get_all_fluent_exp(problem, fluent):
                problem.set_initial_value(ground, problem.initial_value(ground))
            problem.fluents_defaults[fluent] = em.FALSE()


def _check(problem: Problem, options: PlannerOptions) -> None:
    """Refuse what the C++ engine would answer otherwise than the options ask."""
    if options.debug:
        raise CppEngineError("it gives no trace (the debug option)")
    if options.flow_encoding != "sum":
        raise CppEngineError("it has one flow encoding, 'sum'")
    for fluent in problem.fluents:
        if fluent.type.is_bool_type():
            continue
        if not (fluent.type.is_int_type() or fluent.type.is_real_type()):
            raise CppEngineError(f"fluent {fluent.name} is neither boolean nor numeric")
        if problem.fluents_defaults.get(fluent) is None:
            for ground in get_all_fluent_exp(problem, fluent):
                if problem.initial_value(ground) is None:
                    raise CppEngineError(f"{ground} has no initial value")


def degree_of_change(problem: Problem) -> int:
    """The highest degree in time of the change of a fluent: 1 if all rates are constant."""
    rates: dict[Fluent, list[FNode]] = {}
    durative = [a for a in problem.actions if isinstance(a, DurativeAction)]
    for effect in (
        *(e for p in problem.processes for e in p.effects),
        *(e for a in durative for effects in a.continuous_effects.values() for e in effects),
    ):
        rates.setdefault(effect.fluent.fluent(), []).append(effect.value)
    degrees = dict.fromkeys(rates, 1)

    def degree(rate: FNode) -> int:
        if rate.is_fluent_exp():
            return degrees.get(rate.fluent(), 0)
        below = [degree(arg) for arg in rate.args]
        return sum(below) if rate.is_times() else max(below, default=0)

    for _ in rates:  # as many rounds as a chain of fluents can be long
        degrees = {f: 1 + max(map(degree, values)) for f, values in rates.items()}
    return max(degrees.values(), default=0)


def slower(problem: Problem) -> str | None:
    """Why the Python engine is the better choice for a problem that both take, if it is.

    The C++ encoding asks of a cubic flow that no event is missed between two
    happenings, with constraints on its derivatives. On the ``generator_events``
    benchmarks z3 then takes minutes for what it finds in a second without them.
    """
    if problem.events and degree_of_change(problem) > 2:
        return "a problem with events and change of degree 3 or more is faster in Python"
    return None


class CppEncoder(Encoder):
    """The encoding of a problem by RanTanPlan, in a z3 solver.

    :raises CppEngineError: when it cannot do what is asked.
    """

    def __init__(self, problem: Problem, options: PlannerOptions):
        problem = problem.clone()  # missing initial values are filled in
        define_missing_values(problem, options.undefined_numeric_default)
        _check(problem, options)
        _false_by_default(problem)
        self.timed = bool(
            problem.processes
            or problem.events
            or problem.timed_effects
            or any(isinstance(a, DurativeAction) for a in problem.actions)
        )
        try:
            from .rantanplan.encoding import Encoding

            # With time, an action may end where another starts: one start at a
            # happening is asked for in encode() instead.
            self._encoding = Encoding(
                problem,
                strategy="seq" if options.sequential and not self.timed else "f",
                epsilon=options.min_happening_gap,
            )
        except ImportError as error:
            raise CppEngineError(f"it cannot be imported: {error}") from error
        except (UPException, UPValueError) as error:
            raise CppEngineError(str(error)) from error
        if problem.quality_metrics:
            warnings.warn(
                "quality metrics are ignored: pysmtplan returns the first plan found",
                stacklevel=4,
            )
        super().__init__(self._ground(problem), options)

        self.t: list[z3.ArithRef] = []
        self.sta: dict[int, list[z3.BoolRef]] = {op.id: [] for op in self.g.plan_operators}
        self.end: dict[int, list[z3.BoolRef]] = {op.id: [] for op in self.g.durative_actions}
        self._goals: list[z3.BoolRef] = []
        self._states: list[list[z3.ExprRef]] = []
        if self._encoding.unsolvable:
            self.add(z3.BoolVal(False))
            self._states.append([])
        else:
            self._states.append(self._state())

    def _ground(self, problem: Problem) -> CppGroundProblem:
        em = problem.environment.expression_manager
        actions: list[GroundOperator] = []
        durative: dict[tuple, GroundOperator] = {}
        # what each of the encoding's steps is: an operator, and whether it ends
        self._steps: list[tuple[int, bool]] = []
        for name, arguments, part in self._encoding.actions:
            key = (name, arguments)
            if part == "whole":
                op = GroundOperator(len(actions) + len(durative), name, arguments)
                actions.append(op)
            else:
                op = durative.get(key) or durative.setdefault(
                    key, GroundOperator(len(actions) + len(durative), name, arguments)
                )
            self._steps.append((op.id, part == "end"))

        self._position: dict[FNode, int] = {}
        for position, (name, arguments) in enumerate(self._encoding.atoms):
            if problem.has_fluent(name):  # with time, the encoding has some of its own
                objects = [em.ObjectExp(problem.object(a)) for a in arguments]
                self._position[em.FluentExp(problem.fluent(name), objects)] = position
        ordered = sorted(self._position, key=str)
        literals = [f for f in ordered if f.type.is_bool_type()]
        functions = [f for f in ordered if not f.type.is_bool_type()]
        return CppGroundProblem(
            problem=problem,
            literals=literals,
            functions=functions,
            literal_index={f: i for i, f in enumerate(literals)},
            function_index={f: i for i, f in enumerate(functions)},
            actions=actions,
            durative_actions=list(durative.values()),
        )

    def _state(self) -> list[z3.ExprRef]:
        # Numbers are integers if the whole problem is; here they are always
        # reals, so that a fraction compares with any of them.
        return [z3.ToReal(x) if z3.is_int(x) else x for x in self._encoding.state()]

    def encode(self, H: int) -> None:
        for h in range(self.H, H):
            if self._encoding.unsolvable:
                self.t.append(z3.RealVal(h * self.opt.min_happening_gap))
                self._states.append([])
                self._goals.append(z3.BoolVal(False))
                continue
            formulas = self._encoding.extend()
            self.solver.add(formulas)
            self.assertions += len(formulas)
            self._goals.append(self._encoding.goal())
            self._states.append(self._state())
            for (op_id, ends), happens in zip(self._steps, self._encoding.steps(), strict=True):
                (self.end if ends else self.sta)[op_id].append(happens)
            waiting = self._encoding.waiting()
            if waiting is None:  # no time in the problem: as soon as can be
                self.t.append(z3.RealVal(h * self.opt.min_happening_gap))
            else:
                self.t.append(self.t[-1] + waiting if self.t else waiting)
            if self.opt.sequential and self.timed and len(self.sta) > 1:
                self.add(z3.AtMost(*(starts[h] for starts in self.sta.values()), 1))
        self.H = max(self.H, H)

    def _goal_at(self, H: int) -> list[z3.BoolRef]:
        return [self._goals[H - 1]]

    def _value(self, fluent: FNode, happenings: int) -> z3.ExprRef:
        return self._states[happenings][self._position[fluent]]

    def duration(self, model: z3.ModelRef, op_id: int, h: int) -> Fraction | None:
        if op_id not in self.end:
            return None
        end = next(
            later for later in range(h + 1, self.H) if model_value(model, self.end[op_id][later])
        )
        return model_value(model, self.t[end]) - model_value(model, self.t[h])
