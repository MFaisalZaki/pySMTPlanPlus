"""Iterative deepening over the number of happenings."""

from __future__ import annotations

import sys
import time
import warnings
from collections.abc import Callable, Generator, Iterable, Mapping
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import z3
from unified_planning.io import PDDLWriter
from unified_planning.model import FNode, Problem
from unified_planning.plans import ActionInstance, TimeTriggeredPlan

from .cpp import CppEncoder, CppEngineError, CppGroundProblem, slower
from .encoder import Encoder, HappeningEncoder, model_value, z3_or
from .errors import PySMTPlanError
from .grounding import GroundProblem, ground
from .options import PlannerOptions
from .pddl import load_problem

Outcome = Mapping[FNode, "bool | int | Fraction"]
"""The values some ground fluents end on."""

SideConstraints = Callable[[Encoder, int], Iterable[z3.BoolRef]]
"""What to ask of plans besides the problem, over the variables of the encoding.
Called once for each number of happenings, when they are encoded. It returns
what a plan of exactly that length must satisfy; what holds of its happenings
whatever follows, it may ``add`` to the encoder itself."""


@dataclass(frozen=True)
class HappeningTrace:
    """Debug information about a single happening of the found model."""

    index: int
    time: Fraction
    events: tuple[str, ...] = ()
    running: tuple[str, ...] = ()
    ended: tuple[str, ...] = ()
    literals: tuple[str, ...] = ()
    values: tuple[tuple[str, Fraction], ...] = ()


@dataclass
class PlannerResult:
    """Outcome of a planning run.

    ``plan`` is a unified-planning ``TimeTriggeredPlan`` over the actions of
    the problem given to the planner, ``happenings`` the number of happenings
    of the encoding it was found in and ``trace`` the state at each of them
    (only with the ``debug`` option).
    """

    plan: TimeTriggeredPlan | None
    happenings_tried: list[int]
    elapsed: float
    timed_out: bool = False
    trace: list[HappeningTrace] = field(default_factory=list)

    @property
    def happenings(self) -> int | None:
        return self.happenings_tried[-1] if self.plan is not None else None

    @property
    def found(self) -> bool:
        return self.plan is not None


class Planner:
    """SMTPlan+ style planner: ground, integrate, then deepen over happenings."""

    def __init__(
        self,
        problem: Problem,
        options: PlannerOptions | None = None,
        side_constraints: SideConstraints | None = None,
    ):
        self.options = options or PlannerOptions()
        self.side_constraints = side_constraints
        self._constrained: set[int] = set()
        self.problem = problem
        self.ground: GroundProblem | CppGroundProblem
        self.encoder: Encoder
        self.engine = self.options.engine  # "cpp" or "python", once it is made
        if self.engine != "python":
            started = time.perf_counter()
            try:
                if self.engine == "auto" and (reason := slower(problem)):
                    raise CppEngineError(reason)
                self.encoder = CppEncoder(problem, self.options)
            except CppEngineError as error:
                if self.engine == "cpp":
                    raise
                self._log(f"Not the C++ engine: {error}")
                if isinstance(error.__cause__, ImportError):
                    warnings.warn(f"pysmtplan runs in Python: {error}", stacklevel=2)
            else:
                self.engine = "cpp"
                self.ground = self.encoder.g
                self._log(f"Grounded:\t{time.perf_counter() - started:.3f} seconds (C++)")
                return
        self.engine = "python"
        started = time.perf_counter()
        self.ground = ground(problem, self.options.undefined_numeric_default)
        self._log(f"Grounded:\t{time.perf_counter() - started:.3f} seconds")
        started = time.perf_counter()
        from .algebra import Algebraist  # it loads sympy, which the C++ engine does without

        self.algebra = Algebraist(self.ground)
        self._log(f"Algebra:\t{time.perf_counter() - started:.3f} seconds")
        self.encoder = HappeningEncoder(self.ground, self.algebra, self.options)

    @classmethod
    def from_files(
        cls,
        domain: str | Path,
        problem: str | Path,
        options: PlannerOptions | None = None,
    ) -> Planner:
        options = options or PlannerOptions()
        return cls(load_problem(domain, problem, normalize=options.normalize_pddl), options)

    def _log(self, message: str) -> None:
        if self.options.verbose:
            print(message, file=sys.stderr)

    def horizons(self):
        h = self.options.lower_bound
        while self.options.upper_bound is None or h <= self.options.upper_bound:
            yield h
            h += self.options.step_size

    def _encode(self, H: int) -> None:
        """The encoding for ``H`` happenings, with the side constraints."""
        self.encoder.encode(H)
        if self.side_constraints is not None and H not in self._constrained:
            self._constrained.add(H)
            for constraint in self.side_constraints(self.encoder, H):
                self.encoder.require(H, constraint)

    def to_smt2(self, happenings: int | None = None) -> str:
        """The SMT-LIB 2 encoding for the given (default: lower bound) horizon."""
        H = happenings or self.options.lower_bound
        self._encode(H)
        return self.encoder.to_smt2(H)

    def solve(self) -> PlannerResult:
        """Run iterative deepening and return the first plan found."""
        search = self.solve_all(())
        try:
            return next(search)
        except StopIteration as end:
            return end.value

    def solve_all(
        self, fluents: Iterable[FNode], forbidden: Iterable[Outcome] = ()
    ) -> Generator[PlannerResult, None, PlannerResult]:
        """Every outcome over ``fluents``, each with a plan of the fewest happenings.

        An outcome is the values the ground ``fluents`` end on, together. Each
        plan found forbids its outcome to the ones after it, so no two plans
        end alike; the outcomes in ``forbidden`` are never reached. A fluent
        that is no state variable of the ground problem ends as it began in
        every plan and is left out.

        The generator returns the result that ended the search, one without a
        plan: every outcome within ``upper_bound`` was found unless it timed
        out. Without an upper bound it does not end by itself.
        """
        ground, limit = self.ground, self.options.time_limit
        fluents = list(fluents)
        varied = [f for f in fluents if f in ground.literal_index or f in ground.function_index]
        fixed = [f for f in fluents if f not in varied]
        outcomes = [
            {f: o[f] for f in varied if f in o}
            for o in forbidden
            # an outcome that a fluent which never changes rules out is not reached anyway
            if all(self._begins(f) == o[f] for f in fixed if f in o)
        ]
        started = time.perf_counter()
        tried: list[int] = []

        def result(plan=None, **details) -> PlannerResult:
            return PlannerResult(plan, list(tried), time.perf_counter() - started, **details)

        def forbid(H: int, outcome: Outcome) -> None:
            differs = [self.encoder.value(f, H) != v for f, v in outcome.items()]
            self.encoder.require(H, z3_or(differs))

        for H in self.horizons():
            step_started = time.perf_counter()
            if limit is not None and step_started - started >= limit:
                return result(timed_out=True)
            self._encode(H)
            for outcome in outcomes:
                forbid(H, outcome)
            self._log(f"Encoded {H}:\t{time.perf_counter() - step_started:.3f} seconds")
            while True:
                step_started = time.perf_counter()
                if limit is not None:
                    left = limit - (step_started - started)
                    if left <= 0:
                        return result(timed_out=True)
                    each = self.options.solver_timeout
                    self.encoder.timeout = left if each is None else min(left, each)
                answer = self.encoder.check(H)
                if H not in tried:
                    tried.append(H)
                elapsed = time.perf_counter() - step_started
                self._log(f"Solved {H}:\t{elapsed:.3f} seconds ({answer})")
                if answer == z3.unsat:
                    break
                if answer == z3.unknown:
                    reason = self.encoder.reason_unknown()
                    if "timeout" in reason or "canceled" in reason:
                        return result(timed_out=True)
                    raise PySMTPlanError(f"solver returned unknown: {reason}")
                model = self.encoder.model()
                trace = self.extract_trace(model, H) if self.options.debug else []
                outcomes.append({f: model_value(model, self.encoder.value(f, H)) for f in varied})
                forbid(H, outcomes[-1])
                self._log(f"Total time:\t{time.perf_counter() - started:.3f} seconds")
                yield result(self.extract_plan(model, H), trace=trace)
        return result()

    def _begins(self, fluent: FNode) -> bool | int | Fraction:
        return self.ground.problem.initial_value(fluent).constant_value()

    def plan(self) -> TimeTriggeredPlan | None:
        """Convenience wrapper around :meth:`solve`."""
        return self.solve().plan

    def format_plan(self, plan: TimeTriggeredPlan) -> str:
        """The plan as text, one ``time: (action arguments)[duration]`` line per action."""
        return PDDLWriter(self.problem).get_plan(plan)

    # -- plan extraction ---------------------------------------------------

    def extract_plan(self, model: z3.ModelRef, H: int) -> TimeTriggeredPlan:
        enc = self.encoder
        em = self.problem.environment.expression_manager
        steps: list[tuple[Fraction, ActionInstance, Fraction | None]] = []
        for h in range(H):
            time_h = model_value(model, enc.t[h])
            for op in self.ground.plan_operators:
                if not model_value(model, enc.sta[op.id][h]):
                    continue
                duration = enc.duration(model, op.id, h)
                arguments = tuple(em.ObjectExp(self.problem.object(name)) for name in op.parameters)
                instance = ActionInstance(self.problem.action(op.name), arguments)
                steps.append((time_h, instance, duration))
        return TimeTriggeredPlan(steps, self.problem.environment)

    def extract_trace(self, model: z3.ModelRef, H: int) -> list[HappeningTrace]:
        enc = self.encoder
        last = enc.B - 1
        trace: list[HappeningTrace] = []
        for h in range(H):
            events = tuple(
                f"{ev.label}@{b}"
                for ev in self.ground.events
                for b in range(enc.B - 1)
                if model_value(model, enc.ev[ev.id][h][b])
            )
            running = tuple(
                op.label
                for op in (*self.ground.durative_actions, *self.ground.processes)
                if model_value(model, enc.run[op.id][h])
            )
            ended = tuple(
                op.label
                for op in (*self.ground.durative_actions, *self.ground.processes)
                if model_value(model, enc.end[op.id][h])
            )
            literals = tuple(
                str(lit)
                for i, lit in enumerate(self.ground.literals)
                if model_value(model, enc.lit[i][h][last])
            )
            values = tuple(
                (str(fn), model_value(model, enc.fn[i][h][last]))
                for i, fn in enumerate(self.ground.functions)
            )
            trace.append(
                HappeningTrace(
                    h, model_value(model, enc.t[h]), events, running, ended, literals, values
                )
            )
        return trace


def plan(
    domain: str | Path,
    problem: str | Path,
    options: PlannerOptions | None = None,
) -> TimeTriggeredPlan | None:
    """Plan for a domain/problem pair and return the plan, or ``None``."""
    return Planner.from_files(domain, problem, options).plan()
