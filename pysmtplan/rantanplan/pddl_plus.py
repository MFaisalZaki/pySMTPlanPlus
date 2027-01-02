"""Problems with continuous time: processes, events, durative actions, timed
effects, and (with any of these) trajectory constraints.

`lower` rewrites such a problem into one with instantaneous actions only, which
the converter and every pass of the C++ side can take as they are, and says for
each action what it stands for (`TransitionKind`):

    ACTION     chosen by the planner: the problem's instantaneous actions, and
               the start and the end of its durative ones
    EVENT      happens as soon as its precondition holds: the problem's events,
               timed effects, and what follows a trajectory constraint
    PROCESS    its increases are rates of change per unit of time
    INVARIANT  its precondition must never hold while time passes: the negation
               of an over-all condition or of an `always` constraint

The C++ side encodes the last three around the actions (HappeningPlanner).
`Lowered.plan` maps a plan back. See developer-docs/pddl-plus.md.
"""
from collections import OrderedDict
from fractions import Fraction
from itertools import product
from typing import Dict, List, NamedTuple, Optional, Tuple

from unified_planning.engines.compilers.utils import get_fresh_name
from unified_planning.exceptions import UPException
from unified_planning.model import (
    DurativeAction, Fluent, FNode, InstantaneousAction, Parameter, Problem, Variable)
from unified_planning.plans import ActionInstance, TimeTriggeredPlan

from . import _rantanplan

Kind = _rantanplan.TransitionKind


def has_continuous_time(problem: Problem) -> bool:
    """Whether the problem has anything that takes, or waits for, time."""
    return bool(problem.processes or problem.events or problem.timed_effects
                or problem.timed_goals
                or any(isinstance(a, DurativeAction) for a in problem.actions))


class _Role(NamedTuple):
    """What a lowered action stands for in a plan."""
    action: object  # the problem's own action
    part: str       # "whole", "start" or "end"


class Lowered(NamedTuple):
    problem: Problem
    kinds: Dict[str, Kind]   # by action name; those not in it are ACTIONs
    roles: Dict[str, _Role]  # by action name, for the ACTIONs

    def plan(self, steps: List[Tuple[Fraction, ActionInstance]]) -> TimeTriggeredPlan:
        """The plan for the original problem, given when each action of the
        lowered one happens, in order."""
        timed: list = []
        running: Dict[tuple, int] = {}
        for time, instance in steps:
            action, part = self.roles[instance.action.name]
            parameters = instance.actual_parameters
            if part == "end":
                index = running.pop((action.name, parameters))
                start, original, _ = timed[index]
                timed[index] = (start, original, time - start)
                continue
            if part == "start":
                running[action.name, parameters] = len(timed)
            timed.append((time, ActionInstance(action, parameters), None))
        assert not running, "a durative action has no end"
        return TimeTriggeredPlan(timed, self.problem.environment)


def lower(problem: Problem) -> Lowered:
    """Lower a problem for which has_continuous_time() holds. Raises
    UPException on what is not supported."""
    return _Lowering(problem).run()


class _Lowering:
    def __init__(self, problem: Problem):
        self.source = problem
        self.env = problem.environment
        self.em = self.env.expression_manager
        self.tm = self.env.type_manager
        self.kinds: Dict[str, Kind] = {}
        self.roles: Dict[str, _Role] = {}
        self._violated: Optional[FNode] = None

    def run(self) -> Lowered:
        source = self.source
        self._check()

        # Everything but what is lowered below. A metric says which plan is
        # best, and only satisficing search takes these problems.
        out = self.out = source.clone()
        out.clear_actions()
        out.clear_events()
        out.clear_processes()
        out.clear_timed_effects()
        out.clear_trajectory_constraints()
        out.clear_quality_metrics()

        # What keeps its name comes first, so that fresh names avoid it.
        durative = []
        for action in source.actions:
            if isinstance(action, DurativeAction):
                durative.append(action)
                continue
            out.add_action(action.clone())
            self.roles[action.name] = _Role(action, "whole")
        for event in source.events:
            self._add(event.name, event.parameters, event.preconditions,
                      event.effects, Kind.EVENT, fresh=False)
        for process in source.processes:
            self._add_process(process.name, process.parameters, process.preconditions,
                              process.effects, fresh=False)

        # A clock. Always there, which also tells the C++ side of a problem
        # with only durative actions that time passes in it.
        self.now = self._fluent("now", self.tm.RealType())
        clock = self._add("clock", [], [], [], Kind.PROCESS)
        clock.add_increase_effect(self.now, 1)

        fluents_in = self.env.free_vars_extractor.get
        self._read_at_the_end = {
            f.fluent() for c in [*source.goals, *source.trajectory_constraints]
            for f in fluents_in(c)}

        for action in durative:
            self._lower_durative(action)
        for index, (timing, effects) in enumerate(source.timed_effects.items()):
            self._lower_timed_effects(index, timing, effects)
        for constraint in source.trajectory_constraints:
            self._lower_constraint(constraint, [])
        return Lowered(out, self.kinds, self.roles)

    # ── Refusals ─────────────────────────────────────────────────────────

    def _check(self) -> None:
        source = self.source
        if source.timed_goals:
            raise UPException("Timed goals are not supported.")
        if getattr(source, "self_overlapping", False):
            raise UPException(
                "Self-overlapping durative actions are not supported.")
        for fluent in source.fluents:
            t = fluent.type
            if (t.is_int_type() or t.is_real_type()) and (
                    t.lower_bound is not None or t.upper_bound is not None):
                raise UPException(
                    f"Numeric fluent '{fluent.name}' has declared bounds, which are "
                    f"not supported in a problem with continuous time; state them as "
                    f"an `always` constraint instead.")

    @staticmethod
    def _check_change(effect, where: str) -> None:
        if not effect.fluent.type.is_real_type():
            raise UPException(
                f"{where} changes '{effect.fluent}' continuously, which is not a "
                f"real-valued fluent.")
        if effect.is_conditional() or effect.forall:
            raise UPException(f"{where} has a conditional or universal continuous "
                              f"effect, which is not supported.")

    # ── Building blocks ──────────────────────────────────────────────────

    def _fluent(self, name, value_type, parameters=()) -> FNode:
        """A new fluent, false or 0 at first, applied to `parameters`."""
        fluent = Fluent(get_fresh_name(self.out, name), value_type,
                        OrderedDict((p.name, p.type) for p in parameters), self.env)
        default = self.em.FALSE() if value_type.is_bool_type() else self.em.Int(0)
        self.out.add_fluent(fluent, default_initial_value=default)
        return self.em.FluentExp(fluent, tuple(self.em.ParameterExp(p) for p in parameters))

    def _add(self, name, parameters, preconditions, effects, kind,
             fresh=True) -> InstantaneousAction:
        action = InstantaneousAction(
            get_fresh_name(self.out, name) if fresh else name,
            OrderedDict((p.name, p.type) for p in parameters), self.env)
        for condition in preconditions:
            action.add_precondition(condition)
        for effect in effects:
            action._add_effect_instance(effect.clone())
        self.out.add_action(action)
        if kind != Kind.ACTION:
            self.kinds[action.name] = kind
        return action

    def _add_process(self, name, parameters, preconditions, effects, fresh=True) -> None:
        process = self._add(name, parameters, preconditions, [], Kind.PROCESS, fresh)
        for effect in effects:
            self._check_change(effect, f"'{name}'")
            if effect.is_continuous_increase():
                process.add_increase_effect(effect.fluent, effect.value)
            else:
                process.add_decrease_effect(effect.fluent, effect.value)

    def _add_invariant(self, name, parameters, conditions) -> None:
        """The conditions must never hold together. Every action needs an
        effect, so it has one: a fact that must not hold in the goal."""
        self._add(name, parameters, conditions, [], Kind.INVARIANT).add_effect(
            self.violated, True)

    @property
    def violated(self) -> FNode:
        if self._violated is None:
            self._violated = self._fluent("violated", self.tm.BoolType())
            self.out.add_goal(self.em.Not(self._violated))
        return self._violated

    def _add_goal_for_all(self, goal: FNode, parameters) -> None:
        """`goal`, written over `parameters`, for all their values."""
        if parameters:
            variables = [Variable(p.name, p.type, self.env) for p in parameters]
            goal = self.em.Forall(
                self.env.substituter.substitute(goal, {
                    self.em.ParameterExp(p): self.em.VariableExp(v)
                    for p, v in zip(parameters, variables)}),
                *variables)
        self.out.add_goal(goal)

    # ── Durative actions ─────────────────────────────────────────────────

    def _lower_durative(self, a: DurativeAction) -> None:
        em, now, params = self.em, self.now, a.parameters
        if any(not p.type.is_user_type() for p in params):
            raise UPException(f"Durative action '{a.name}' has a parameter that is "
                              f"not an object, which is not supported.")

        running = self._fluent(f"running_{a.name}", self.tm.BoolType(), params)
        self._add_goal_for_all(em.Not(running), params)

        # The start and the end, which share the action's conditions and effects.
        start = self._add(f"start_{a.name}", params, [em.Not(running)], [], Kind.ACTION)
        end = self._add(f"end_{a.name}", params, [running], [], Kind.ACTION)
        self.roles[start.name] = _Role(a, "start")
        self.roles[end.name] = _Role(a, "end")
        start.add_effect(running, True)
        end.add_effect(running, False)

        # The duration, whose bounds are read at the start.
        duration = a.duration
        def deadline(name, length):
            fluent = self._fluent(f"{name}_{a.name}", self.tm.RealType(), params)
            start.add_effect(fluent, em.Plus(now, length))
            return fluent
        earliest = deadline("earliest", duration.lower)
        latest = earliest if duration.lower == duration.upper \
            else deadline("latest", duration.upper)
        end.add_precondition((em.LT if duration.is_left_open() else em.LE)(earliest, now))
        end.add_precondition((em.LT if duration.is_right_open() else em.LE)(now, latest))
        lower = duration.lower.simplify()
        if not (lower.is_constant() and lower.constant_value() > 0):
            end.add_precondition(em.LT(deadline("since", em.Int(0)), now))

        for interval, conditions in a.conditions.items():
            at_start, over_all, at_end = self._parts(a, interval)
            for condition in conditions:
                if at_start:
                    start.add_precondition(condition)
                if at_end:
                    end.add_precondition(condition)
                if over_all:
                    self._add_invariant(f"during_{a.name}", params,
                                        [running, em.Not(condition)])
        for timing, effects in a.effects.items():
            if timing.delay != 0:
                raise UPException(f"Durative action '{a.name}' has an effect that is "
                                  f"neither at its start nor at its end: {timing}.")
            for effect in effects:
                (start if timing.is_from_start() else end)._add_effect_instance(effect.clone())
        for interval, effects in a.continuous_effects.items():
            if not self._parts(a, interval)[1]:
                raise UPException(f"Durative action '{a.name}' has a continuous effect "
                                  f"that does not last from its start to its end.")
            self._add_process(f"while_{a.name}", params, [running], effects)

    @staticmethod
    def _parts(action, interval) -> Tuple[bool, bool, bool]:
        """Whether an interval has the start, the inside and the end of an action."""
        lower, upper = interval.lower, interval.upper
        if lower.delay != 0 or upper.delay != 0 or (
                lower.is_from_end() and upper.is_from_start()):
            raise UPException(f"Durative action '{action.name}' has a condition or an "
                              f"effect over an unsupported interval: {interval}.")
        if lower == upper:
            return lower.is_from_start(), False, lower.is_from_end()
        return not interval.is_left_open(), True, not interval.is_right_open()

    # ── Timed effects ────────────────────────────────────────────────────

    def _lower_timed_effects(self, index, timing, effects) -> None:
        if not timing.is_from_start():  # either start is that of the plan
            raise UPException(f"Effects at {timing} are not supported.")
        done = self._fluent(f"done_at_{index}", self.tm.BoolType())
        event = self._add(f"at_{index}", [],
                          [self.em.Not(done), self.em.GE(self.now, self.em.Real(
                              Fraction(timing.delay)))],
                          effects, Kind.EVENT)
        event.add_effect(done, True)
        # A plan may end before a timed effect, unless that could undo what the
        # plan is for: Unified Planning's validator applies them all first.
        if any(e.fluent.fluent() in self._read_at_the_end for e in effects):
            self.out.add_goal(done)
        for name in self.roles:
            self._keep_apart(self.out.action(name), timing, effects)

    def _keep_apart(self, action: InstantaneousAction, timing, effects) -> None:
        """No action at the very instant of a timed effect that it interferes
        with: like two actions, they must not be simultaneous."""
        em, fluents_in = self.em, self.env.free_vars_extractor.get

        def split(written_by):
            read, written = set(), set()
            for e in written_by:
                written.add(e.fluent)
                read |= fluents_in(e.condition) | fluents_in(e.value)
            return read, written

        now_read, now_written = split(effects)
        read, written = split(action.effects)
        for condition in action.preconditions:
            read |= fluents_in(condition)
        clashes = []
        for mine, theirs in [*product(read | written, now_written), *product(written, now_read)]:
            if mine.fluent() != theirs.fluent():
                continue
            # Only for the parameters that make them one and the same
            same = [em.Equals(a, b) for a, b in zip(mine.args, theirs.args)
                    if a != b and a.is_parameter_exp() and b.is_object_exp()]
            differ = any(a != b and a.is_object_exp() and b.is_object_exp()
                         for a, b in zip(mine.args, theirs.args))
            if not differ:
                clashes.append(em.And(same))
        if clashes:
            at_once = em.Equals(self.now, em.Real(Fraction(timing.delay)))
            action.add_precondition(em.Not(em.And(at_once, em.Or(set(clashes)))))

    # ── Trajectory constraints ───────────────────────────────────────────

    def _lower_constraint(self, c: FNode, params) -> None:
        """Each constraint is a small automaton over facts, which events move.
        `params` are the variables it is quantified over."""
        em = self.em
        if c.is_and():
            for arg in c.args:
                self._lower_constraint(arg, params)
            return
        if c.is_forall():
            fresh = [Parameter(v.name, v.type, self.env) for v in c.variables()]
            body = self.env.substituter.substitute(c.arg(0), {
                em.VariableExp(v): em.ParameterExp(p)
                for v, p in zip(c.variables(), fresh)})
            self._lower_constraint(body, params + fresh)
            return

        def fact(name):
            return self._fluent(name, self.tm.BoolType(), params)

        def when(conditions, target, value=True):
            self._add("follow", params, conditions, [], Kind.EVENT).add_effect(target, value)

        if c.is_always():
            self._add_invariant("never", params, [em.Not(c.arg(0))])
        elif c.is_sometime():
            seen = fact("seen")
            when([c.arg(0), em.Not(seen)], seen)
            self._add_goal_for_all(seen, params)
        elif c.is_at_most_once():
            begun, ended = fact("begun"), fact("ended")
            when([c.arg(0), em.Not(begun)], begun)
            when([begun, em.Not(ended), em.Not(c.arg(0))], ended)
            when([ended, c.arg(0), em.Not(self.violated)], self.violated)
        elif c.is_sometime_before():
            # Before a state where the first holds, one where the second does.
            seen = fact("seen")
            when([c.arg(1), em.Not(seen)], seen)
            when([c.arg(0), em.Not(seen), em.Not(self.violated)], self.violated)
        elif c.is_sometime_after():
            owed = fact("owed")
            when([c.arg(0), em.Not(c.arg(1)), em.Not(owed)], owed)
            when([owed, c.arg(1)], owed, False)
            self._add_goal_for_all(em.Not(owed), params)
        else:
            raise UPException(f"Unsupported trajectory constraint: {c}")

