"""Grounding of a unified-planning PDDL+ problem.

unified-planning ships a grounder, but it refuses problems with processes or
events, so this module instantiates operators itself with the expression
substituter and simplifier of unified-planning.  Static fluents (fluents no
operator, event, process or timed initial literal ever modifies) are replaced
by their initial value and operators whose conditions then simplify to
``false`` are dropped, mirroring the ``filterOps`` step of VAL that the
original SMTPlan relies on.
"""

from __future__ import annotations

import itertools
import warnings
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from fractions import Fraction

from unified_planning.model import (
    DurativeAction,
    Effect,
    EffectKind,
    Event,
    Fluent,
    FNode,
    InstantaneousAction,
    Problem,
    Process,
)

from .errors import UnsupportedFeatureError

Operator = "GroundAction | GroundDurativeAction | GroundProcess | GroundEvent"


def to_fraction(value: object) -> Fraction:
    """Convert a numeric constant of unified-planning to a Fraction."""
    if isinstance(value, Fraction):
        return value
    if isinstance(value, bool):
        raise TypeError("boolean is not a number")
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, float):
        return Fraction(repr(value))
    if isinstance(value, str):
        return Fraction(value)
    raise TypeError(f"cannot convert {value!r} to a Fraction")


@dataclass(frozen=True)
class GroundEffect:
    """A ground effect: a fluent, how it changes and the value expression."""

    fluent: FNode
    kind: EffectKind
    value: FNode

    @property
    def is_boolean(self) -> bool:
        return self.fluent.fluent().type.is_bool_type()

    @property
    def is_add(self) -> bool:
        return self.is_boolean and self.value.is_true()

    @property
    def is_delete(self) -> bool:
        return self.is_boolean and self.value.is_false()

    @property
    def is_continuous(self) -> bool:
        return self.kind in (EffectKind.CONTINUOUS_INCREASE, EffectKind.CONTINUOUS_DECREASE)


@dataclass
class GroundAction:
    """An instantaneous action."""

    id: int
    name: str
    parameters: tuple[str, ...]
    preconditions: list[FNode]
    effects: list[GroundEffect]

    @property
    def label(self) -> str:
        return "(" + " ".join((self.name, *self.parameters)) + ")"


@dataclass
class GroundDurativeAction:
    """A durative action with start, end and over-all parts."""

    id: int
    name: str
    parameters: tuple[str, ...]
    duration_lower: FNode
    duration_upper: FNode
    lower_open: bool
    upper_open: bool
    start_conditions: list[FNode] = field(default_factory=list)
    overall_conditions: list[FNode] = field(default_factory=list)
    end_conditions: list[FNode] = field(default_factory=list)
    start_effects: list[GroundEffect] = field(default_factory=list)
    end_effects: list[GroundEffect] = field(default_factory=list)
    continuous_effects: list[GroundEffect] = field(default_factory=list)

    @property
    def label(self) -> str:
        return "(" + " ".join((self.name, *self.parameters)) + ")"


@dataclass
class GroundProcess:
    """A process: runs whenever its precondition holds, with continuous effects."""

    id: int
    name: str
    parameters: tuple[str, ...]
    preconditions: list[FNode]
    effects: list[GroundEffect]

    @property
    def label(self) -> str:
        return "(" + " ".join((self.name, *self.parameters)) + ")"


@dataclass
class GroundEvent:
    """An event: fires instantaneously whenever its precondition holds."""

    id: int
    name: str
    parameters: tuple[str, ...]
    preconditions: list[FNode]
    effects: list[GroundEffect]

    @property
    def label(self) -> str:
        return "(" + " ".join((self.name, *self.parameters)) + ")"


@dataclass
class GroundTIL:
    """The effects of the timed initial literals scheduled at one time point."""

    id: int
    time: Fraction
    effects: list[GroundEffect]


@dataclass
class GroundProblem:
    """The grounded problem consumed by the algebraist and the encoder."""

    problem: Problem
    literals: list[FNode]
    functions: list[FNode]
    literal_index: dict[FNode, int]
    function_index: dict[FNode, int]
    initial_true: set[FNode]
    initial_values: dict[FNode, Fraction]
    static_values: dict[FNode, FNode]
    goals: list[FNode]
    actions: list[GroundAction]
    durative_actions: list[GroundDurativeAction]
    processes: list[GroundProcess]
    events: list[GroundEvent]
    tils: list[GroundTIL]

    @property
    def operators(
        self,
    ) -> Iterator[GroundAction | GroundDurativeAction | GroundProcess | GroundEvent]:
        yield from self.actions
        yield from self.durative_actions
        yield from self.processes
        yield from self.events

    @property
    def plan_operators(self) -> Iterator[GroundAction | GroundDurativeAction]:
        """Operators that can appear in a plan (actions, not processes or events)."""
        yield from self.actions
        yield from self.durative_actions

    def label(self, operator_id: int) -> str:
        for op in self.operators:
            if op.id == operator_id:
                return op.label
        raise KeyError(operator_id)


def flatten_conjunction(expr: FNode) -> list[FNode]:
    """Split a (possibly nested) conjunction into its conjuncts."""
    if expr.is_and():
        out: list[FNode] = []
        for arg in expr.args:
            out.extend(flatten_conjunction(arg))
        return out
    if expr.is_true():
        return []
    return [expr]


def collect_fluents(expr: FNode) -> Iterator[FNode]:
    """Yield every ground fluent expression occurring in ``expr``."""
    if expr.is_fluent_exp():
        yield expr
    for arg in expr.args:
        yield from collect_fluents(arg)


def compute_static_fluents(problem: Problem) -> set[Fluent]:
    """Fluents never modified by any operator, event, process or TIL."""
    modified: set[Fluent] = set()

    def mark(effects: Iterable[Effect]) -> None:
        for effect in effects:
            modified.add(effect.fluent.fluent())

    for action in problem.actions:
        if isinstance(action, InstantaneousAction):
            mark(action.effects)
        elif isinstance(action, DurativeAction):
            for effects in action.effects.values():
                mark(effects)
            for effects in action.continuous_effects.values():
                mark(effects)
    for process in problem.processes:
        mark(process.effects)
    for event in problem.events:
        mark(event.effects)
    for effects in problem.timed_effects.values():
        mark(effects)
    return {f for f in problem.fluents if f not in modified}


class _Grounder:
    def __init__(self, problem: Problem, undefined_numeric_default: Fraction | None = None):
        self.problem = problem
        self.undefined_numeric_default = undefined_numeric_default
        env = problem.environment
        self.em = env.expression_manager
        self.substituter = env.substituter
        self.simplifier = env.simplifier
        self.static_fluents = compute_static_fluents(problem)
        self.static_values: dict[FNode, FNode] = {}
        self.initial_true: set[FNode] = set()
        self.initial_values: dict[FNode, Fraction] = {}
        for fluent_exp, value in problem.initial_values.items():
            if fluent_exp.fluent() in self.static_fluents:
                self.static_values[fluent_exp] = value
            elif fluent_exp.fluent().type.is_bool_type():
                if value.is_true():
                    self.initial_true.add(fluent_exp)
            else:
                self.initial_values[fluent_exp] = to_fraction(value.constant_value())
        self.next_id = 0

    # -- helpers ---------------------------------------------------------

    def new_id(self) -> int:
        self.next_id += 1
        return self.next_id - 1

    def resolve(self, expr: FNode, subs: dict[FNode, FNode]) -> FNode:
        """Instantiate parameters, replace static fluents and simplify."""
        expr = self.substituter.substitute(expr, subs)
        expr = self.substituter.substitute(expr, self.static_values)
        expr = self.simplifier.simplify(expr)
        if any(f.fluent() in self.static_fluents for f in collect_fluents(expr)):
            # a static fluent without an initial value survived simplification
            self._default_undefined_statics(expr)
            expr = self.substituter.substitute(expr, self.static_values)
            expr = self.simplifier.simplify(expr)
        return expr

    def _default_undefined_statics(self, expr: FNode) -> None:
        """Static fluents without an initial value get the default, or are an error."""
        for fluent_exp in collect_fluents(expr):
            if fluent_exp.fluent() not in self.static_fluents:
                continue
            if fluent_exp.fluent().type.is_bool_type():
                self.static_values[fluent_exp] = self.em.FALSE()
            elif self.undefined_numeric_default is not None:
                self.static_values[fluent_exp] = self.em.Real(self.undefined_numeric_default)
            else:
                raise UnsupportedFeatureError(
                    f"static fluent {fluent_exp} has no value in the initial state "
                    "(use undefined_numeric_default to give it one)"
                )

    def conditions(self, exprs: Iterable[FNode], subs: dict[FNode, FNode]) -> list[FNode] | None:
        """Ground conditions; ``None`` when one of them is statically false."""
        out: list[FNode] = []
        for expr in exprs:
            for conjunct in flatten_conjunction(self.resolve(expr, subs)):
                if conjunct.is_false():
                    return None
                out.append(conjunct)
        return out

    def effect(self, effect: Effect, subs: dict[FNode, FNode], where: str) -> GroundEffect:
        if effect.is_conditional():
            raise UnsupportedFeatureError(f"conditional effects are not supported ({where})")
        if effect.is_forall():
            raise UnsupportedFeatureError(
                f"universally quantified effects are not supported ({where})"
            )
        fluent_exp = self.simplifier.simplify(self.substituter.substitute(effect.fluent, subs))
        value = self.resolve(effect.value, subs)
        return GroundEffect(fluent_exp, effect.kind, value)

    def bindings(self, parameters) -> Iterator[tuple[tuple[str, ...], dict[FNode, FNode]]]:
        domains = [list(self.problem.objects(p.type)) for p in parameters]
        for objects in itertools.product(*domains):
            names = tuple(o.name for o in objects)
            subs = {
                self.em.ParameterExp(p): self.em.ObjectExp(o)
                for p, o in zip(parameters, objects, strict=True)
            }
            yield names, subs

    # -- operators -------------------------------------------------------

    def ground_action(self, action: InstantaneousAction) -> Iterator[GroundAction]:
        for names, subs in self.bindings(action.parameters):
            pre = self.conditions(action.preconditions, subs)
            if pre is None:
                continue
            effects = [self.effect(e, subs, action.name) for e in action.effects]
            yield GroundAction(self.new_id(), action.name, names, pre, effects)

    def ground_durative(self, action: DurativeAction) -> Iterator[GroundDurativeAction]:
        for names, subs in self.bindings(action.parameters):
            lower = self.resolve(action.duration.lower, subs)
            upper = self.resolve(action.duration.upper, subs)
            op = GroundDurativeAction(
                self.new_id(),
                action.name,
                names,
                lower,
                upper,
                action.duration.is_left_open(),
                action.duration.is_right_open(),
            )
            applicable = True
            for interval, conds in action.conditions.items():
                ground = self.conditions(conds, subs)
                if ground is None:
                    applicable = False
                    break
                lo, hi = interval.lower, interval.upper
                if lo.delay != 0 or hi.delay != 0:
                    raise UnsupportedFeatureError(
                        f"conditions with time delays are not supported ({action.name})"
                    )
                if lo.is_from_start() and hi.is_from_start():
                    op.start_conditions.extend(ground)
                elif lo.is_from_end() and hi.is_from_end():
                    op.end_conditions.extend(ground)
                elif lo.is_from_start() and hi.is_from_end():
                    op.overall_conditions.extend(ground)
                else:
                    raise UnsupportedFeatureError(
                        f"unsupported condition interval {interval} in {action.name}"
                    )
            if not applicable:
                continue
            for timing, effects in action.effects.items():
                if timing.delay != 0:
                    raise UnsupportedFeatureError(
                        f"effects with time delays are not supported ({action.name})"
                    )
                target = op.start_effects if timing.is_from_start() else op.end_effects
                target.extend(self.effect(e, subs, action.name) for e in effects)
            for interval, effects in action.continuous_effects.items():
                if not (interval.lower.is_from_start() and interval.upper.is_from_end()):
                    raise UnsupportedFeatureError(
                        f"continuous effects must span the whole action ({action.name})"
                    )
                for e in effects:
                    ground = self.effect(e, subs, action.name)
                    if not ground.is_continuous:
                        raise UnsupportedFeatureError(
                            f"unexpected effect kind {ground.kind} in continuous effects"
                        )
                    op.continuous_effects.append(ground)
            yield op

    def ground_process(self, process: Process) -> Iterator[GroundProcess]:
        for names, subs in self.bindings(process.parameters):
            pre = self.conditions(process.preconditions, subs)
            if pre is None:
                continue
            effects = [self.effect(e, subs, process.name) for e in process.effects]
            for e in effects:
                if not e.is_continuous:
                    raise UnsupportedFeatureError(
                        f"process {process.name} has a discrete effect on {e.fluent}"
                    )
            yield GroundProcess(self.new_id(), process.name, names, pre, effects)

    def ground_event(self, event: Event) -> Iterator[GroundEvent]:
        for names, subs in self.bindings(event.parameters):
            pre = self.conditions(event.preconditions, subs)
            if pre is None:
                continue
            effects = [self.effect(e, subs, event.name) for e in event.effects]
            for e in effects:
                if e.is_continuous:
                    raise UnsupportedFeatureError(
                        f"event {event.name} has a continuous effect on {e.fluent}"
                    )
            yield GroundEvent(self.new_id(), event.name, names, pre, effects)

    def ground_tils(self) -> list[GroundTIL]:
        by_time: dict[Fraction, list[GroundEffect]] = {}
        for timing, effects in self.problem.timed_effects.items():
            if timing.is_from_end():
                raise UnsupportedFeatureError("timed effects relative to the end are not supported")
            time = to_fraction(timing.delay)
            if time < 0:
                raise UnsupportedFeatureError(f"timed initial literal at negative time {time}")
            for e in effects:
                ground = self.effect(e, {}, f"timed initial literal at {time}")
                if ground.kind not in (EffectKind.ASSIGN,):
                    raise UnsupportedFeatureError(
                        "timed initial effects must be literals or assignments"
                    )
                by_time.setdefault(time, []).append(ground)
        return [GroundTIL(i, time, by_time[time]) for i, time in enumerate(sorted(by_time))]

    # -- driver ----------------------------------------------------------

    def run(self) -> GroundProblem:
        problem = self.problem
        if problem.timed_goals:
            raise UnsupportedFeatureError("timed goals are not supported")
        if problem.trajectory_constraints:
            raise UnsupportedFeatureError("trajectory constraints are not supported")
        if problem.quality_metrics:
            warnings.warn(
                "quality metrics are ignored: pysmtplan returns the first plan found",
                stacklevel=3,
            )

        actions: list[GroundAction] = []
        durative: list[GroundDurativeAction] = []
        for action in problem.actions:
            if isinstance(action, InstantaneousAction):
                actions.extend(self.ground_action(action))
            elif isinstance(action, DurativeAction):
                durative.extend(self.ground_durative(action))
            else:
                raise UnsupportedFeatureError(f"unsupported action type {type(action).__name__}")
        processes = [g for p in problem.processes for g in self.ground_process(p)]
        events = [g for e in problem.events for g in self.ground_event(e)]
        tils = self.ground_tils()
        goals = self.conditions(problem.goals, {})
        if goals is None:
            goals = [self.em.FALSE()]

        mentioned: set[FNode] = set(self.initial_true)
        mentioned.update(self.initial_values)

        def scan(exprs: Iterable[FNode]) -> None:
            for expr in exprs:
                mentioned.update(collect_fluents(expr))

        def scan_effects(effects: Iterable[GroundEffect]) -> None:
            for e in effects:
                mentioned.add(e.fluent)
                mentioned.update(collect_fluents(e.value))

        scan(goals)
        for a in actions:
            scan(a.preconditions)
            scan_effects(a.effects)
        for d in durative:
            scan([d.duration_lower, d.duration_upper])
            scan(d.start_conditions)
            scan(d.overall_conditions)
            scan(d.end_conditions)
            scan_effects(d.start_effects)
            scan_effects(d.end_effects)
            scan_effects(d.continuous_effects)
        for p in processes:
            scan(p.preconditions)
            scan_effects(p.effects)
        for ev in events:
            scan(ev.preconditions)
            scan_effects(ev.effects)
        for til in tils:
            scan_effects(til.effects)

        ordered = sorted(mentioned, key=str)
        literals = [f for f in ordered if f.fluent().type.is_bool_type()]
        functions = [f for f in ordered if not f.fluent().type.is_bool_type()]
        undefined = [f for f in functions if f not in self.initial_values]
        if undefined and self.undefined_numeric_default is not None:
            for f in undefined:
                self.initial_values[f] = self.undefined_numeric_default
        elif undefined:
            names = ", ".join(str(f) for f in undefined)
            warnings.warn(
                f"numeric fluents without an initial value are left unconstrained: {names}",
                stacklevel=3,
            )
        return GroundProblem(
            problem=problem,
            literals=literals,
            functions=functions,
            literal_index={f: i for i, f in enumerate(literals)},
            function_index={f: i for i, f in enumerate(functions)},
            initial_true=self.initial_true,
            initial_values=self.initial_values,
            static_values=self.static_values,
            goals=goals,
            actions=actions,
            durative_actions=durative,
            processes=processes,
            events=events,
            tils=tils,
        )


def ground(problem: Problem, undefined_numeric_default: Fraction | None = None) -> GroundProblem:
    """Ground a unified-planning problem.

    ``undefined_numeric_default`` is assigned to numeric fluents the initial
    state leaves undefined; when it is ``None`` they stay unconstrained.
    """
    return _Grounder(problem, undefined_numeric_default).run()
