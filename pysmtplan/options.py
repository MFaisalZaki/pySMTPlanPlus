"""Planner configuration."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

ENGINES = ("auto", "cpp", "python")


@dataclass
class PlannerOptions:
    """Options controlling the encoding and the iterative deepening search.

    The names mirror the command line flags of the original SMTPlan+:

    * ``engine`` says what makes the encoding: ``"cpp"`` is the C++ core of
      RanTanPlan, ``"python"`` this package's own encoder, and ``"auto"``
      (default) is the C++ core unless it cannot do what is asked or is known
      to be much slower at it. See "Two
      engines" in the README.
    * ``lower_bound`` / ``upper_bound`` / ``step_size`` control the iterative
      deepening over the number of happenings (``-l``, ``-u``, ``-s``).
      ``upper_bound=None`` means unlimited.
    * ``cascade_bound`` bounds the length of the chain of events and actions
      that may occur at a single happening (``-c``, minimum 2). Only the
      Python engine needs it; the C++ one finds its own.
    * ``min_happening_gap`` is the minimum time between two consecutive
      happenings (the original hard codes 1/10).
    * ``solver`` is ``"default"`` for z3's general solver (with a fallback to
      the ``qfnra-nlsat`` tactic when it answers *unknown*) or
      ``"qfnra-nlsat"`` for the tactic the original uses exclusively.
    * ``flow_encoding`` selects how continuous change between happenings is
      encoded: ``"sum"`` (default) writes each fluent as its previous value
      plus one guarded term per operator, ``"cases"`` reproduces the original
      encoder's one implication per combination of running operators.  The
      default solver works best with ``"sum"``, the nlsat tactic with
      ``"cases"``.
    * ``sequential`` lets at most one action start at each happening, instead
      of every set of actions that do not interfere.
    * ``undefined_numeric_default`` gives numeric fluents without an initial
      value this value instead of leaving them unconstrained (the original
      leaves them unconstrained, which is what ``None`` does).
    """

    lower_bound: int = 1
    upper_bound: int | None = None
    step_size: int = 1
    cascade_bound: int = 2
    min_happening_gap: Fraction = Fraction(1, 10)
    solver: str = "default"
    flow_encoding: str = "sum"
    sequential: bool = False
    undefined_numeric_default: Fraction | None = None
    solver_timeout: float | None = None
    time_limit: float | None = None
    random_seed: int | None = None
    normalize_pddl: bool = True
    verbose: bool = False
    debug: bool = False
    engine: str = "auto"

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
        if self.engine not in ENGINES:
            raise ValueError("engine must be 'auto', 'cpp' or 'python'")
        if self.solver not in ("qfnra-nlsat", "default"):
            raise ValueError("solver must be 'qfnra-nlsat' or 'default'")
        if self.flow_encoding not in ("sum", "cases"):
            raise ValueError("flow_encoding must be 'sum' or 'cases'")
        if self.undefined_numeric_default is not None:
            self.undefined_numeric_default = Fraction(self.undefined_numeric_default)
