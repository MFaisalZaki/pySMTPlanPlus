import warnings
from fractions import Fraction
from pathlib import Path
from typing import NamedTuple

import pytest

from pysmtplan import Planner, PlannerOptions, load_problem_from_strings

BENCHMARKS = Path(__file__).resolve().parent.parent / "benchmarks"


def pytest_addoption(parser):
    parser.addoption(
        "--engine",
        choices=("auto", "python"),
        default="auto",
        help="the engine of the tests that are not about engines",
    )


@pytest.fixture(autouse=True)
def _engine(request, monkeypatch):
    if request.module.__name__.endswith("test_engines"):
        return
    chosen = request.config.getoption("--engine")
    plain = PlannerOptions.__init__

    def init(self, *args, engine=chosen, **options):
        plain(self, *args, engine=engine, **options)

    monkeypatch.setattr(PlannerOptions, "__init__", init)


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
