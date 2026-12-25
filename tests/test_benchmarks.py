"""Plans for the original SMTPlan benchmarks, validated by simple simulators."""

from fractions import Fraction

import pytest

from pysmtplan import Planner, PlannerOptions
from pysmtplan.cli import main

from .conftest import benchmark, steps


def _solve(group, domain, problem, **options):
    planner = Planner.from_files(*benchmark(group, domain, problem), PlannerOptions(**options))
    result = planner.solve()
    assert result.plan is not None, "no plan found"
    return steps(result.plan)


def test_generator_linear_plan_is_valid():
    plan = _solve(
        "generator_linear", "gen_linear_domain.pddl", "gen_linear_prob01.pddl", upper_bound=6
    )
    generate = [s for s in plan if s.name == "generate"]
    refuels = [s for s in plan if s.name == "refuel"]
    assert len(generate) == 1 and refuels
    (gen,) = generate
    # simulate the piecewise linear fuel level and check the over-all conditions
    events = sorted(
        {gen.time, gen.time + gen.duration}
        | {s.time for s in refuels}
        | {s.time + s.duration for s in refuels}
    )
    fuel = Fraction(990)
    for t0, t1 in zip(events, events[1:], strict=False):
        rate = 0
        if gen.time <= t0 < gen.time + gen.duration:
            rate -= 1
        for r in refuels:
            if r.time <= t0 < r.time + r.duration:
                rate += 2
                assert fuel < 1000
        fuel += rate * (t1 - t0)
        assert fuel >= 0
    assert fuel >= 0


def test_car_plan_is_valid():
    # without a seed z3 now and then runs for minutes on this non-linear problem
    options = {"upper_bound": 6, "random_seed": 2}
    plan = _solve("car_nodrag", "car_domain_nodrag.pddl", "car_prob01.pddl", **options)
    assert plan[-1].name == "stop"
    a = v = d = Fraction(0)
    now = Fraction(0)
    for step in plan:
        dt = step.time - now
        d += v * dt + a * dt * dt / 2
        v += a * dt
        now = step.time
        assert v < 100 or a < 1, "engine would have exploded"
        if step.name == "accelerate":
            assert a < 1
            a += 1
        elif step.name == "decelerate":
            assert a > -1
            a -= 1
        elif step.name == "stop":
            assert v == 0 and d >= 30 and now <= 50


def test_generator_events_plan_uses_the_tank():
    plan = _solve(
        "generator_events", "gen_events_domain.pddl", "gen_events_prob01.pddl", upper_bound=6
    )
    names = [s.name for s in plan]
    assert "generate" in names and "refuel" in names


@pytest.mark.slow
def test_nonlinear_generator():
    plan = _solve(
        "generator_nonlinear",
        "gen_nonlinear_domain.pddl",
        "gen_nonlinear_prob01.pddl",
        upper_bound=6,
    )
    assert any(s.name == "refuel" for s in plan)


def test_cli_prints_a_plan(capsys):
    domain, problem = benchmark(
        "generator_linear", "gen_linear_domain.pddl", "gen_linear_prob01.pddl"
    )
    assert main([str(domain), str(problem), "-u", "6"]) == 0
    out = capsys.readouterr().out
    assert "(generate gen)[1000]" in out


def test_cli_reports_missing_plan(capsys):
    domain, problem = benchmark(
        "generator_linear", "gen_linear_domain.pddl", "gen_linear_prob01.pddl"
    )
    assert main([str(domain), str(problem), "-u", "2"]) == 1
    assert "No plan found in 2 happenings" in capsys.readouterr().out
