import warnings
from pathlib import Path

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


def benchmark(group: str, domain: str, problem: str) -> tuple[Path, Path]:
    return BENCHMARKS / group / domain, BENCHMARKS / group / problem
