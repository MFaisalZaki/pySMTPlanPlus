"""pysmtplan: PDDL+ planning through compilation to SMT.

A Python reimplementation of SMTPlan+ (https://github.com/KCL-Planning/SMTPlan)
built on unified-planning (parsing, grounding support, plans) and z3 (SMT solving). The C++ core of
RanTanPlan makes the encoding, or else a Python encoder with sympy (symbolic integration of
continuous change).
"""

from .cpp import CppEngineError
from .errors import AlgebraError, PDDLLoadError, PySMTPlanError, UnsupportedFeatureError
from .options import PlannerOptions
from .pddl import load_problem, load_problem_from_strings
from .planner import HappeningTrace, Planner, PlannerResult, plan

__all__ = [
    "AlgebraError",
    "CppEngineError",
    "HappeningTrace",
    "PDDLLoadError",
    "Planner",
    "PlannerOptions",
    "PlannerResult",
    "PySMTPlanError",
    "UnsupportedFeatureError",
    "load_problem",
    "load_problem_from_strings",
    "plan",
]

__version__ = "0.1.0"
