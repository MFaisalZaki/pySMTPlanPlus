import warnings
from fractions import Fraction
from pathlib import Path
from typing import NamedTuple

import pytest

from pysmtplan import Planner, PlannerOptions, load_problem_from_strings

BENCHMARKS = Path(__file__).resolve().parent.parent / "benchmarks"


@pytest.fixture(autouse=True)
def _quiet_unified_planning():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def make_planner(domain: str, problem: str, **options) -> Planner:
    """Build a planner from PDDL strings."""
    return Planner(load_problem_from_strings(domain, problem), PlannerOptions(**options))


class Step(NamedTuple):
    time: Fraction
    name: str
    duration: Fraction | None


def steps(plan) -> list[Step]:
    """The actions of a unified-planning TimeTriggeredPlan, in plan order."""
    return [
        Step(time, instance.action.name, duration)
        for time, instance, duration in plan.timed_actions
    ]


def benchmark(group: str, domain: str, problem: str) -> tuple[Path, Path]:
    return BENCHMARKS / group / domain, BENCHMARKS / group / problem
