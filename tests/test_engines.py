"""The C++ engine and the Python one: which one runs, and that they agree."""

import sys
from fractions import Fraction
from random import Random

import pytest
import z3
from unified_planning.shortcuts import (
    Always,
    BoolType,
    Fluent,
    InstantaneousAction,
    Object,
    Problem,
    UserType,
)

from pysmtplan import CppEngineError, Planner, PlannerOptions
from pysmtplan.cli import main
from pysmtplan.cpp import degree_of_change
from pysmtplan.encoder import model_value

from .conftest import benchmark, make_planner, steps
from .test_conditional_effects import random_problem
from .test_semantics import (
    CHAIN_DOMAIN,
    DURATIVE_DOMAIN,
    EVENT_DOMAIN,
    NUMERIC_DOMAIN,
    TRAJECTORY_DOMAIN,
    UNDEFINED_DOMAIN,
)

CHAIN = "(define (problem c) (:domain chain) (:init) (:goal (q)))"
NUMERIC = "(define (problem n) (:domain numeric) (:init (= (x) 0)) (:goal (= (x) 8)))"
DURATIVE = """
(define (problem d) (:domain dur) (:init (= (level) 3)) (:goal (and (done) (= (level) 13))))
"""
EVENT = "(define (problem e) (:domain ev) (:init (= (x) 0)) (:goal (full)))"


@pytest.mark.parametrize(
    "domain, problem",
    [
        (CHAIN_DOMAIN, CHAIN),
        (NUMERIC_DOMAIN, NUMERIC),
        (DURATIVE_DOMAIN, DURATIVE),
        (EVENT_DOMAIN, EVENT),
    ],
)
def test_both_engines_need_the_same_actions(domain, problem):
    plans = {}
    for engine in ("auto", "python"):
        planner = make_planner(domain, problem, upper_bound=5, engine=engine)
        assert planner.engine == ("cpp" if engine == "auto" else "python")
        result = planner.solve()
        # not how often: z3 may add an action that the plan can do without
        plans[engine] = result.happenings, {(s.name, s.duration) for s in steps(result.plan)}
    assert plans["auto"] == plans["python"]


@pytest.mark.parametrize("seed", range(30))
def test_both_engines_reach_the_same_outcomes(seed):
    problem = random_problem(Random(1000 + seed))
    fluents = [f() for f in problem.fluents]
    reached = {}
    for engine in ("cpp", "python"):
        planner = Planner(problem, PlannerOptions(upper_bound=4, sequential=True, engine=engine))
        reached[engine] = {
            (result.happenings, tuple(model_value_at_end(planner, result, f) for f in fluents))
            for result in planner.solve_all(fluents)
        }
    assert reached["cpp"] == reached["python"]


def model_value_at_end(planner, result, fluent):
    return model_value(planner.encoder.model(), planner.encoder.value(fluent, result.happenings))


@pytest.mark.parametrize(
    "options, reason",
    [
        ({"debug": True}, "trace"),
        ({"flow_encoding": "cases"}, "flow encoding"),
    ],
)
def test_what_the_cpp_engine_lacks_runs_in_python(options, reason):
    planner = make_planner(CHAIN_DOMAIN, CHAIN, upper_bound=3, **options)
    assert planner.engine == "python" and planner.solve().found
    with pytest.raises(CppEngineError, match=reason):
        make_planner(CHAIN_DOMAIN, CHAIN, engine="cpp", **options)


def test_problems_the_cpp_engine_refuses_run_in_python():
    unset = "(define (problem u) (:domain undef) (:init (= (x) 1) (= (k) 2)) (:goal (= (x) 1)))"
    assert make_planner(UNDEFINED_DOMAIN, unset).engine == "python"
    assert make_planner(UNDEFINED_DOMAIN, unset, undefined_numeric_default=3).engine == "cpp"
    traj = "(define (problem t) (:domain traj) (:init) (:goal (g)) (:constraints {}))"
    assert make_planner(TRAJECTORY_DOMAIN, traj.format("(sometime (q))")).engine == "python"
    always = traj.format("(always (not (q)))")
    assert make_planner(TRAJECTORY_DOMAIN, always).engine == "python"
    assert make_planner(TRAJECTORY_DOMAIN, always, sequential=True).engine == "cpp"


@pytest.mark.parametrize(
    "group, domain, problem, degree, engine",
    [
        ("car_nodrag", "car_domain_nodrag", "car_prob01", 2, "cpp"),
        ("generator_events", "gen_events_domain", "gen_events_prob06", 3, "python"),
        ("generator_linear", "gen_linear_domain", "gen_linear_prob01", 1, "cpp"),
        ("generator_nonlinear", "gen_nonlinear_domain", "gen_nonlinear_prob01", 3, "cpp"),
    ],
)
def test_events_on_cubic_flows_run_in_python(group, domain, problem, degree, engine):
    files = benchmark(group, domain + ".pddl", problem + ".pddl")
    planner = Planner.from_files(*files, PlannerOptions(undefined_numeric_default=0, upper_bound=4))
    assert degree_of_change(planner.problem) == degree
    assert planner.engine == engine and planner.solve().found


def test_without_the_cpp_engine_the_planner_says_so(monkeypatch):
    monkeypatch.setitem(sys.modules, "pysmtplan.rantanplan.encoding", None)
    with pytest.warns(UserWarning, match="runs in Python"):
        planner = make_planner(CHAIN_DOMAIN, CHAIN, upper_bound=3)
    assert planner.engine == "python" and planner.solve().found
    with pytest.raises(CppEngineError, match="imported"):
        make_planner(CHAIN_DOMAIN, CHAIN, engine="cpp")


def lamps():
    """Lamps, one of which no action can change."""
    lamp = UserType("lamp")
    problem = Problem("lamps")
    on = Fluent("on", BoolType(), l=lamp)
    fixed = Fluent("fixed", BoolType(), l=lamp)
    problem.add_fluent(on, default_initial_value=True)
    problem.add_fluent(fixed, default_initial_value=False)
    a, b = (Object(name, lamp) for name in "ab")
    problem.add_objects([a, b])
    problem.set_initial_value(fixed(b), True)
    off = InstantaneousAction("off", l=lamp)
    off.add_precondition(~fixed(off.parameter("l")))
    off.add_effect(on(off.parameter("l")), False)
    problem.add_action(off)
    return problem, on(a), on(b)


@pytest.mark.parametrize("engine", ["cpp", "python"])
def test_a_fluent_that_never_changes_has_its_value(engine):
    problem, a, b = lamps()
    seen = []

    def look(encoder, H):
        seen.append((encoder.value(a, 0), encoder.value(b, H)))
        return [z3.Not(encoder.value(a, H)), encoder.value(b, H)]

    planner = Planner(problem, PlannerOptions(upper_bound=2, engine=engine), look)
    (result,) = planner.solve_all([a, b])
    assert [str(i) for _, i, _ in result.plan.timed_actions] == ["off(a)"]
    # It rules out the first outcome by itself; the second is the one plan's
    options = PlannerOptions(upper_bound=2, engine=engine)
    never, only = {a: False, b: False}, {a: False, b: True}
    assert len(list(Planner(problem, options).solve_all([a, b], forbidden=[never]))) == 2
    assert len(list(Planner(problem, options).solve_all([a, b], forbidden=[only]))) == 1


def test_no_plan_of_any_length():
    asked = []
    problem, _, b = lamps()
    problem.add_goal(~b)
    planner = Planner(problem, PlannerOptions(upper_bound=3), lambda e, H: asked.append(H) or [])
    result = planner.solve()
    assert planner.engine == "cpp" and not planner.ground.actions
    assert not result.found and result.happenings_tried == asked == [1, 2, 3]
    solver = z3.Solver()
    solver.from_string(planner.to_smt2(2))
    assert solver.check() == z3.unsat


def test_one_start_at_a_happening_but_ends_with_it():
    domain = """
    (define (domain two) (:requirements :durative-actions)
      (:predicates (p) (q))
      (:durative-action a :parameters () :duration (= ?duration 5)
        :condition () :effect (at end (p)))
      (:durative-action b :parameters () :duration (= ?duration 5)
        :condition () :effect (at end (q))))
    """
    problem = "(define (problem t) (:domain two) (:init) (:goal (and (p) (q))))"
    for engine in ("cpp", "python"):
        planner = make_planner(domain, problem, upper_bound=6, sequential=True, engine=engine)
        plan = planner.solve().plan
        assert len({s.time for s in steps(plan)}) == 2
        assert {s.duration for s in steps(plan)} == {5}


def test_times_keep_the_gap():
    planner = make_planner(NUMERIC_DOMAIN, NUMERIC, min_happening_gap=Fraction(1, 2), engine="cpp")
    first, second = steps(planner.solve().plan)
    assert first.time == 0 and second.time - first.time >= Fraction(1, 2)


def test_always_holds_in_every_state():
    problem, a, _ = lamps()
    problem.add_goal(~a)
    problem.add_trajectory_constraint(Always(a))
    planner = Planner(problem, PlannerOptions(upper_bound=3, sequential=True))
    assert planner.engine == "cpp" and not planner.solve().found


def test_cli_chooses_the_engine(capsys):
    domain, problem = benchmark(
        "generator_linear", "gen_linear_domain.pddl", "gen_linear_prob01.pddl"
    )
    for engine in ("auto", "cpp", "python"):
        assert main([str(domain), str(problem), "-u", "6", "--engine", engine]) == 0
        assert "(generate gen)[1000]" in capsys.readouterr().out
    assert main([str(domain), str(problem), "--engine", "cpp", "-d"]) == 2
    assert "trace" in capsys.readouterr().err
