"""Iterative deepening over the number of happenings."""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path

import z3
from unified_planning.model import Problem

from .algebra import Algebraist
from .encoder import HappeningEncoder, model_value
from .errors import PySMTPlanError
from .grounding import GroundProblem, ground
from .options import PlannerOptions
from .pddl import load_problem
from .plan import HappeningTrace, Plan, PlanStep


@dataclass
class PlannerResult:
    """Outcome of a planning run."""

    plan: Plan | None
    happenings_tried: list[int]
    elapsed: float
    timed_out: bool = False

    @property
    def found(self) -> bool:
        return self.plan is not None


class Planner:
    """SMTPlan+ style planner: ground, integrate, then deepen over happenings."""

    def __init__(self, problem: Problem, options: PlannerOptions | None = None):
        self.options = options or PlannerOptions()
        self.problem = problem
        started = time.perf_counter()
        self.ground: GroundProblem = ground(problem, self.options.undefined_numeric_default)
        self._log(f"Grounded:\t{time.perf_counter() - started:.3f} seconds")
        started = time.perf_counter()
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

    def to_smt2(self, happenings: int | None = None) -> str:
        """The SMT-LIB 2 encoding for the given (default: lower bound) horizon."""
        return self.encoder.to_smt2(happenings or self.options.lower_bound)

    def solve(self) -> PlannerResult:
        """Run iterative deepening and return the first plan found."""
        started = time.perf_counter()
        tried: list[int] = []
        for H in self.horizons():
            if self.options.time_limit is not None:
                remaining = self.options.time_limit - (time.perf_counter() - started)
                if remaining <= 0:
                    return PlannerResult(None, tried, time.perf_counter() - started, timed_out=True)
                if self.options.solver_timeout is None:
                    self.encoder.solver.set("timeout", int(remaining * 1000))
            step_started = time.perf_counter()
            self.encoder.encode(H)
            self._log(f"Encoded {H}:\t{time.perf_counter() - step_started:.3f} seconds")
            step_started = time.perf_counter()
            result = self.encoder.check(H)
            tried.append(H)
            self._log(f"Solved {H}:\t{time.perf_counter() - step_started:.3f} seconds ({result})")
            if result == z3.sat:
                plan = self.extract_plan(self.encoder.model(), H)
                elapsed = time.perf_counter() - started
                self._log(f"Total time:\t{elapsed:.3f} seconds")
                return PlannerResult(plan, tried, elapsed)
            if result == z3.unknown:
                reason = self.encoder.reason_unknown()
                if "timeout" in reason or "canceled" in reason:
                    return PlannerResult(None, tried, time.perf_counter() - started, timed_out=True)
                raise PySMTPlanError(f"solver returned unknown: {reason}")
        return PlannerResult(None, tried, time.perf_counter() - started)

    def plan(self) -> Plan | None:
        """Convenience wrapper around :meth:`solve`."""
        return self.solve().plan

    # -- plan extraction ---------------------------------------------------

    def extract_plan(self, model: z3.ModelRef, H: int) -> Plan:
        enc = self.encoder
        steps: list[PlanStep] = []
        for h in range(H):
            time_h = model_value(model, enc.t[h])
            for op in self.ground.plan_operators:
                if model_value(model, enc.sta[op.id][h]) is not True:
                    continue
                duration = None
                if op.id in enc.dur:
                    duration = model_value(model, enc.dur[op.id][h])
                steps.append(PlanStep(time_h, op.name, op.parameters, duration))
        plan = Plan(steps=steps, happenings=H)
        if self.options.debug:
            plan.trace = self.extract_trace(model, H)
        return plan

    def extract_trace(self, model: z3.ModelRef, H: int) -> list[HappeningTrace]:
        enc = self.encoder
        last = enc.B - 1
        trace: list[HappeningTrace] = []
        for h in range(H):
            events = tuple(
                f"{ev.label}@{b}"
                for ev in self.ground.events
                for b in range(enc.B - 1)
                if model_value(model, enc.ev[ev.id][h][b]) is True
            )
            running = tuple(
                op.label
                for op in (*self.ground.durative_actions, *self.ground.processes)
                if model_value(model, enc.run[op.id][h]) is True
            )
            ended = tuple(
                op.label
                for op in (*self.ground.durative_actions, *self.ground.processes)
                if model_value(model, enc.end[op.id][h]) is True
            )
            literals = tuple(
                str(lit)
                for i, lit in enumerate(self.ground.literals)
                if model_value(model, enc.lit[i][h][last]) is True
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
) -> Plan | None:
    """Plan for a domain/problem pair and return the plan, or ``None``."""
    return Planner.from_files(domain, problem, options).plan()
