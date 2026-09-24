"""Planner configuration."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction


@dataclass
class PlannerOptions:
    """Options controlling the encoding and the iterative deepening search.

    The names mirror the command line flags of the original SMTPlan+:

    * ``lower_bound`` / ``upper_bound`` / ``step_size`` control the iterative
      deepening over the number of happenings (``-l``, ``-u``, ``-s``).
      ``upper_bound=None`` means unlimited.
    * ``cascade_bound`` bounds the length of the chain of events and actions
      that may occur at a single happening (``-c``, minimum 2).
    * ``min_happening_gap`` is the minimum time between two consecutive
      happenings (the original hard codes 1/10).
    * ``flow_encoding`` selects how continuous change between happenings is
      encoded: ``"sum"`` (default) writes each fluent as its previous value
      plus one guarded term per operator, ``"cases"`` reproduces the original
      encoder's one implication per combination of running operators.
    """

    lower_bound: int = 1
    upper_bound: int | None = None
    step_size: int = 1
    cascade_bound: int = 2
    min_happening_gap: Fraction = Fraction(1, 10)
    solver: str = "qfnra-nlsat"
    flow_encoding: str = "sum"
    solver_timeout: float | None = None
    time_limit: float | None = None
    random_seed: int | None = None
    normalize_pddl: bool = True
    verbose: bool = False
    debug: bool = False

    def __post_init__(self) -> None:
        if self.lower_bound < 1:
            raise ValueError("lower_bound must be at least 1")
        if self.upper_bound is not None and self.upper_bound < 0:
            self.upper_bound = None
        if self.step_size < 1:
            raise ValueError("step_size must be at least 1")
        if self.cascade_bound < 2:
            self.cascade_bound = 2
        self.min_happening_gap = Fraction(self.min_happening_gap)
        if self.min_happening_gap <= 0:
            raise ValueError("min_happening_gap must be positive")
        if self.solver not in ("qfnra-nlsat", "default"):
            raise ValueError("solver must be 'qfnra-nlsat' or 'default'")
        if self.flow_encoding not in ("sum", "cases"):
            raise ValueError("flow_encoding must be 'sum' or 'cases'")
