"""What keeps the encoding small: only what can change is in it, and it is built once."""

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

from pysmtplan import Planner, PlannerOptions
from pysmtplan.encoder import model_value

from .conftest import benchmark, make_planner, steps
from .test_conditional_effects import random_problem
from .test_semantics import EVENT_DOMAIN, NUMERIC_DOMAIN, TRAJECTORY_DOMAIN

NUMERIC = "(define (problem n) (:domain numeric) (:init (= (x) 0)) (:goal (= (x) 8)))"
EVENT = "(define (problem e) (:domain ev) (:init (= (x) 0)) (:goal (full)))"
TRAJECTORY = """
(define (problem t) (:domain traj) (:init) (:goal (g)) (:constraints (sometime (q))))
"""


def outcomes(planner, fluents):
    return {
        (
            r.happenings,
            tuple(model_value(planner.encoder.model(), at_end(planner, r, f)) for f in fluents),
        )
        for r in planner.solve_all(fluents)
    }


def at_end(planner, result, fluent):
    return planner.encoder.value(fluent, result.happenings)


def built_anew(planner):
    """The planner, with the constraints of every happening built one by one."""
    planner.encoder._pattern = 10**6
    return planner


@pytest.mark.parametrize("sequential", [True, False])
@pytest.mark.parametrize("seed", range(15))
def test_repeated_happenings_are_as_if_built_anew(seed, sequential):
    problem = random_problem(Random(1000 + seed))
    fluents = [f() for f in problem.fluents]
    options = PlannerOptions(upper_bound=4, sequential=sequential)
    repeated = outcomes(Planner(problem, options), fluents)
    assert repeated == outcomes(built_anew(Planner(problem, options)), fluents)


@pytest.mark.parametrize(
    "domain, problem",
    [(NUMERIC_DOMAIN, NUMERIC), (EVENT_DOMAIN, EVENT), (TRAJECTORY_DOMAIN, TRAJECTORY)],
)
def test_repeated_happenings_are_the_same_formula(domain, problem):
    planner, anew = (make_planner(domain, problem) for _ in range(2))
    built_anew(anew)
    same = z3.Solver()
    left, right = (z3.Solver() for _ in range(2))
    left.from_string(planner.to_smt2(5))
    right.from_string(anew.to_smt2(5))
    same.add(z3.And(*left.assertions()) != z3.And(*right.assertions()))
    assert same.check() == z3.unsat


@pytest.mark.parametrize(
    "group, domain, problem",
    [
        ("generator_linear", "gen_linear_domain", "gen_linear_prob03"),
        ("generator_events", "gen_events_domain", "gen_events_prob02"),
    ],
)
def test_repeated_happenings_with_continuous_change(group, domain, problem):
    files = benchmark(group, domain + ".pddl", problem + ".pddl")
    options = PlannerOptions(undefined_numeric_default=0, upper_bound=6)
    plain, anew = (Planner.from_files(*files, options) for _ in range(2))
    assert plain.solve().happenings == built_anew(anew).solve().happenings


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


def test_a_fluent_that_never_changes_has_its_value():
    problem, a, b = lamps()

    def look(encoder, H):
        return [z3.Not(encoder.value(a, H)), encoder.value(b, H)]

    planner = Planner(problem, PlannerOptions(upper_bound=2), look)
    assert planner.ground.literals == [a]
    (result,) = planner.solve_all([a, b])
    assert [str(i) for _, i, _ in result.plan.timed_actions] == ["off(a)"]
    # It rules out the first outcome by itself; the second is the one plan's
    options = PlannerOptions(upper_bound=2)
    never, only = {a: False, b: False}, {a: False, b: True}
    assert len(list(Planner(problem, options).solve_all([a, b], forbidden=[never]))) == 2
    assert len(list(Planner(problem, options).solve_all([a, b], forbidden=[only]))) == 1


def test_no_plan_of_any_length():
    asked = []
    problem, _, b = lamps()
    problem.add_goal(~b)
    planner = Planner(problem, PlannerOptions(upper_bound=3), lambda e, H: asked.append(H) or [])
    result = planner.solve()
    assert not result.found and result.happenings_tried == asked == [1, 2, 3]
    solver = z3.Solver()
    solver.from_string(planner.to_smt2(2))
    assert solver.check() == z3.unsat


def test_what_no_plan_reaches_is_left_out():
    """`c` needs what only `b` adds, and `b` needs what nothing adds."""
    domain = """
    (define (domain reach) (:predicates (p) (q) (r) (s) (never))
      (:action a :parameters () :precondition (not (p)) :effect (p))
      (:action b :parameters () :precondition (and (p) (never)) :effect (q))
      (:action c :parameters () :precondition (q) :effect (r))
      (:action d :parameters () :precondition (or (q) (p)) :effect (s)))
    """
    problem = "(define (problem x) (:domain reach) (:init) (:goal (s)))"
    planner = make_planner(domain, problem, upper_bound=3)
    assert [a.name for a in planner.ground.actions] == ["a", "d"]
    assert sorted(map(str, planner.ground.literals)) == ["p", "s"]
    assert [s.name for s in steps(planner.solve().plan)] == ["a", "d"]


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
    plan = make_planner(domain, problem, upper_bound=6, sequential=True).solve().plan
    assert len({s.time for s in steps(plan)}) == 2
    assert {s.duration for s in steps(plan)} == {5}


def test_times_keep_the_gap():
    planner = make_planner(NUMERIC_DOMAIN, NUMERIC, min_happening_gap=Fraction(1, 2))
    first, second = steps(planner.solve().plan)
    assert first.time == 0 and second.time - first.time >= Fraction(1, 2)


def test_always_holds_in_every_state():
    problem, a, _ = lamps()
    problem.add_goal(~a)
    problem.add_trajectory_constraint(Always(a))
    assert not Planner(problem, PlannerOptions(upper_bound=3, sequential=True)).solve().found
