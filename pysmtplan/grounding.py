"""Grounding of a unified-planning PDDL+ problem.

unified-planning's ``Grounder`` compiler does not handle processes, events or
continuous effects, so operators are instantiated here, but with the pieces
unified-planning provides: ``GrounderHelper`` enumerates the parameter
bindings (pruning those a static precondition rules out) and its simplifier
replaces static fluents (fluents nothing ever modifies) by their initial
value, ``ExpressionQuantifiersRemover`` expands quantifiers over the objects
and ``FreeVarsExtractor`` collects the fluents an expression reads.
Operators whose conditions simplify to ``false`` are dropped, mirroring the
``filterOps`` step of VAL that the original SMTPlan relies on, and so are those
that no plan can reach (:mod:`pysmtplan.reachability`).
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field, replace
from fractions import Fraction

from unified_planning.engines.compilers import GrounderHelper
from unified_planning.engines.compilers.utils import split_all_ands
from unified_planning.model import (
    DurativeAction,
    Effect,
    EffectKind,
    FNode,
    InstantaneousAction,
    Problem,
)
from unified_planning.model.fluent import get_all_fluent_exp
from unified_planning.model.operators import OperatorKind
from unified_planning.model.walkers import ExpressionQuantifiersRemover

from .errors import UnsupportedFeatureError
from .reachability import Reachability

TRAJECTORY_OPERATORS = (
    OperatorKind.ALWAYS,
    OperatorKind.SOMETIME,
    OperatorKind.AT_MOST_ONCE,
    OperatorKind.SOMETIME_BEFORE,
    OperatorKind.SOMETIME_AFTER,
)


@dataclass(frozen=True)
class GroundEffect:
    """A ground effect: a fluent, how it changes, the value expression and the
    condition it takes place under (``true`` for an unconditional effect)."""

    fluent: FNode
    kind: EffectKind
    value: FNode
    condition: FNode

    @property
    def is_boolean(self) -> bool:
        return self.fluent.type.is_bool_type()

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
class GroundOperator:
    """What every ground operator has: an id, and a name and arguments for its label."""

    id: int
    name: str
    parameters: tuple[str, ...]

    @property
    def label(self) -> str:
        return "(" + " ".join((self.name, *self.parameters)) + ")"


@dataclass
class GroundAction(GroundOperator):
    """An instantaneous action."""

    preconditions: list[FNode]
    effects: list[GroundEffect]

    @property
    def reads(self) -> list[FNode]:
        return self.preconditions

    @property
    def writes(self) -> list[GroundEffect]:
        return self.effects


class GroundProcess(GroundAction):
    """A process: runs whenever its precondition holds, with continuous effects."""

    @property
    def continuous_effects(self) -> list[GroundEffect]:
        return self.effects


class GroundEvent(GroundAction):
    """An event: fires instantaneously whenever its precondition holds."""


@dataclass
class GroundDurativeAction(GroundOperator):
    """A durative action with start, end and over-all parts."""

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
    def reads(self) -> list[FNode]:
        return [
            self.duration_lower,
            self.duration_upper,
            *self.start_conditions,
            *self.overall_conditions,
            *self.end_conditions,
        ]

    @property
    def writes(self) -> list[GroundEffect]:
        return [*self.start_effects, *self.end_effects, *self.continuous_effects]


@dataclass
class GroundTIL:
    """The effects of the timed initial literals scheduled at one time point."""

    id: int
    time: Fraction
    effects: list[GroundEffect]


@dataclass
class GroundProblem:
    """The grounded problem consumed by the algebraist and the encoder.

    Only what can change is here: an operator that can never apply is left out,
    and a fluent that none of the others changes is neither among the literals
    nor the functions, but replaced by its value.
    """

    problem: Problem
    literals: list[FNode]
    functions: list[FNode]
    literal_index: dict[FNode, int]
    function_index: dict[FNode, int]
    initial_true: set[FNode]
    initial_values: dict[FNode, Fraction]
    goals: list[FNode]
    constraints: list[FNode]
    actions: list[GroundAction]
    durative_actions: list[GroundDurativeAction]
    processes: list[GroundProcess]
    events: list[GroundEvent]
    tils: list[GroundTIL]

    @property
    def plan_operators(self) -> Iterator[GroundAction | GroundDurativeAction]:
        """Operators that can appear in a plan (actions, not processes or events)."""
        yield from self.actions
        yield from self.durative_actions

    @property
    def timeless(self) -> bool:
        """Nothing in the problem takes time or happens at a time."""
        return not (self.durative_actions or self.processes or self.events or self.tils)


def define_missing_values(problem: Problem, numeric_default: Fraction | None) -> None:
    """Boolean fluents default to false, numeric ones to ``numeric_default`` if given."""
    em = problem.environment.expression_manager
    for fluent in problem.fluents:
        if problem.fluents_defaults.get(fluent) is not None:
            continue
        if fluent.type.is_bool_type():
            value = em.FALSE()
        elif numeric_default is None:
            continue
        elif fluent.type.is_int_type():
            value = em.Int(int(numeric_default))
        else:
            value = em.Real(numeric_default)
        for fluent_exp in get_all_fluent_exp(problem, fluent):
            if problem.initial_value(fluent_exp) is None:
                problem.set_initial_value(fluent_exp, value)


class _Grounder:
    def __init__(self, problem: Problem, undefined_numeric_default: Fraction | None = None):
        # work on a copy: missing initial values are filled in below
        self.problem = problem = problem.clone()
        env = problem.environment
        self.em = env.expression_manager
        define_missing_values(problem, undefined_numeric_default)
        self.static_fluents = problem.get_static_fluents()
        self.helper = GrounderHelper(problem)  # its simplifier folds static fluents
        self.quantifiers = ExpressionQuantifiersRemover(env)
        self.fluents = env.free_vars_extractor.get
        self.next_id = 0
        self._resolved: dict[FNode, FNode] = {}

    # -- helpers ---------------------------------------------------------

    def new_id(self) -> int:
        self.next_id += 1
        return self.next_id - 1

    def resolve(self, expr: FNode, subs: dict) -> FNode:
        """Instantiate parameters, expand quantifiers, fold static fluents and simplify."""
        if expr.is_constant():
            return expr
        if subs:
            expr = expr.substitute(subs)
        if expr not in self._resolved:
            self._resolved[expr] = self._fold(expr)
        return self._resolved[expr]

    def _fold(self, expr: FNode) -> FNode:
        expr = self.quantifiers.remove_quantifiers(expr, self.problem)
        expr = self.helper.simplifier.simplify(expr)
        for fluent_exp in self.fluents(expr):
            if fluent_exp.fluent() in self.static_fluents:
                raise UnsupportedFeatureError(
                    f"static fluent {fluent_exp} has no value in the initial state "
                    "(use undefined_numeric_default to give it one)"
                )
        return expr

    def conditions(self, exprs: Iterable[FNode], subs: dict) -> list[FNode] | None:
        """Ground conditions; ``None`` when one of them is statically false."""
        conjuncts = split_all_ands([self.resolve(expr, subs) for expr in exprs])
        if any(c.is_false() for c in conjuncts):
            return None
        return [c for c in conjuncts if not c.is_true()]

    def effects(self, effects: Iterable[Effect], subs: dict, where: str) -> list[GroundEffect]:
        """The ground effects that take place together, but those that never do.

        A boolean fluent is only ever added or deleted: assigning it an
        expression is an add where the expression holds and a delete where it
        does not. A delete gives way to an add of the same fluent, as in PDDL.
        """
        em = self.em
        ground: list[GroundEffect] = []
        adds: dict[FNode, list[FNode]] = {}
        for effect in effects:
            if effect.is_forall():
                raise UnsupportedFeatureError(
                    f"universally quantified effects are not supported ({where})"
                )
            fluent = effect.fluent.substitute(subs) if subs else effect.fluent
            condition = self.resolve(effect.condition, subs)
            value = self.resolve(effect.value, subs)
            if not fluent.type.is_bool_type():
                ground.append(GroundEffect(fluent, effect.kind, value, condition))
                continue
            if value.is_bool_constant():
                never = em.FALSE()
                when, unless = (condition, never) if value.is_true() else (never, condition)
            else:
                when = em.And(condition, value).simplify()
                unless = em.And(condition, em.Not(value)).simplify()
            ground.append(GroundEffect(fluent, effect.kind, em.TRUE(), when))
            ground.append(GroundEffect(fluent, effect.kind, em.FALSE(), unless))
            adds.setdefault(fluent, []).append(when)
        kept = []
        for e in ground:
            if e.is_delete and not all(when.is_false() for when in adds[e.fluent]):
                left = em.And(e.condition, em.Not(em.Or(adds[e.fluent]))).simplify()
                e = replace(e, condition=left)
            if not e.condition.is_false():
                kept.append(e)
        return kept

    def unconditional(
        self, effects: Iterable[Effect], subs: dict, where: str
    ) -> list[GroundEffect]:
        """Ground effects of a kind that conditions are not supported for."""
        ground = self.effects(effects, subs, where)
        if not all(e.condition.is_true() for e in ground):
            raise UnsupportedFeatureError(f"conditional effects are not supported ({where})")
        return ground

    def bindings(self, operator) -> Iterator[tuple[tuple[str, ...], dict]]:
        """The argument names and parameter substitution of every instance of ``operator``."""
        for objects in self.helper.get_possible_parameters(operator):
            yield (
                tuple(str(o) for o in objects),
                dict(zip(operator.parameters, objects, strict=True)),
            )

    # -- operators -------------------------------------------------------

    def ground_simple(self, operator, cls: type[GroundAction]) -> Iterator[GroundAction]:
        """Instances of an instantaneous action, a process or an event."""
        for names, subs in self.bindings(operator):
            pre = self.conditions(operator.preconditions, subs)
            if pre is None:
                continue
            ground_effects = self.unconditional if cls is GroundProcess else self.effects
            effects = ground_effects(operator.effects, subs, operator.name)
            for e in effects:
                if cls is GroundProcess and not e.is_continuous:
                    raise UnsupportedFeatureError(
                        f"process {operator.name} has a discrete effect on {e.fluent}"
                    )
                if cls is GroundEvent and e.is_continuous:
                    raise UnsupportedFeatureError(
                        f"event {operator.name} has a continuous effect on {e.fluent}"
                    )
            yield cls(self.new_id(), operator.name, names, pre, effects)

    def ground_durative(self, action: DurativeAction) -> Iterator[GroundDurativeAction]:
        for names, subs in self.bindings(action):
            op = GroundDurativeAction(
                self.new_id(),
                action.name,
                names,
                self.resolve(action.duration.lower, subs),
                self.resolve(action.duration.upper, subs),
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
                target.extend(self.effects(effects, subs, action.name))
            for interval, effects in action.continuous_effects.items():
                if not (interval.lower.is_from_start() and interval.upper.is_from_end()):
                    raise UnsupportedFeatureError(
                        f"continuous effects must span the whole action ({action.name})"
                    )
                op.continuous_effects.extend(self.unconditional(effects, subs, action.name))
            yield op

    def ground_tils(self) -> list[GroundTIL]:
        by_time: dict[Fraction, list[GroundEffect]] = {}
        for timing, effects in self.problem.timed_effects.items():
            if timing.is_from_end():
                raise UnsupportedFeatureError("timed effects relative to the end are not supported")
            time = Fraction(timing.delay)
            if time < 0:
                raise UnsupportedFeatureError(f"timed initial literal at negative time {time}")
            for ground in self.unconditional(effects, {}, f"timed initial literal at {time}"):
                if ground.kind != EffectKind.ASSIGN:
                    raise UnsupportedFeatureError(
                        "timed initial effects must be literals or assignments"
                    )
                by_time.setdefault(time, []).append(ground)
        return [GroundTIL(i, time, by_time[time]) for i, time in enumerate(sorted(by_time))]

    def trajectory_constraints(self) -> list[FNode]:
        """The PDDL3 trajectory constraints, one temporal operator over ground conditions each."""
        resolved = [self.resolve(c, {}) for c in self.problem.trajectory_constraints]
        constraints = [c for c in split_all_ands(resolved) if not c.is_true()]
        for c in constraints:
            if c.node_type not in TRAJECTORY_OPERATORS and not c.is_false():
                raise UnsupportedFeatureError(f"unsupported trajectory constraint {c}")
        return constraints

    # -- driver ----------------------------------------------------------

    def run(self) -> GroundProblem:
        problem = self.problem
        if problem.timed_goals:
            raise UnsupportedFeatureError("timed goals are not supported")
        if problem.quality_metrics:
            warnings.warn(
                "quality metrics are ignored: pysmtplan returns the first plan found",
                stacklevel=3,
            )

        actions: list[GroundAction] = []
        durative: list[GroundDurativeAction] = []
        for action in problem.actions:
            if isinstance(action, InstantaneousAction):
                actions.extend(self.ground_simple(action, GroundAction))
            elif isinstance(action, DurativeAction):
                durative.extend(self.ground_durative(action))
            else:
                raise UnsupportedFeatureError(f"unsupported action type {type(action).__name__}")
        processes = [g for p in problem.processes for g in self.ground_simple(p, GroundProcess)]
        events = [g for e in problem.events for g in self.ground_simple(e, GroundEvent)]
        tils = self.ground_tils()
        goals = self.conditions(problem.goals, {})
        if goals is None:
            goals = [self.em.FALSE()]
        constraints = self.trajectory_constraints()

        reach = Reachability(problem, [*actions, *processes, *events], durative, tils)
        actions, processes, events, durative = (
            [reach.folded(op) for op in ops if reach.applicable(op)]
            for ops in (actions, processes, events, durative)
        )
        goals = reach.conditions(goals)
        if any(goal.is_false() for goal in goals):
            goals = [self.em.FALSE()]
        constraints = [
            c if c.is_false() else self.em.create_node(c.node_type, tuple(map(reach.fold, c.args)))
            for c in constraints
        ]
        tils = [replace(til, effects=reach.effects(til.effects)) for til in tils]

        # the state variables are the fluents something still reads or writes
        mentioned: set[FNode] = set()
        for expr in (*goals, *constraints):
            mentioned |= self.fluents(expr)
        for op in (*actions, *durative, *processes, *events):
            for expr in op.reads:
                mentioned |= self.fluents(expr)
        for effect in (e for op in (*actions, *durative, *processes, *events) for e in op.writes):
            mentioned |= {effect.fluent} | self.fluents(effect.value)
            mentioned |= self.fluents(effect.condition)
        for effect in (e for til in tils for e in til.effects):
            mentioned |= {effect.fluent} | self.fluents(effect.value)

        ordered = sorted(mentioned, key=str)
        literals = [f for f in ordered if f.type.is_bool_type()]
        functions = [f for f in ordered if not f.type.is_bool_type()]
        initial = {f: problem.initial_value(f) for f in ordered}
        undefined = [f for f in functions if initial[f] is None]
        if undefined:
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
            initial_true={f for f in literals if initial[f].is_true()},
            initial_values={
                f: Fraction(initial[f].constant_value())
                for f in functions
                if initial[f] is not None
            },
            goals=goals,
            constraints=constraints,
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
