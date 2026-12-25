"""Every outcome of a problem, and side constraints on the encoding."""

import pytest
import z3

from pysmtplan import Planner, PlannerOptions, load_problem_from_strings

from .conftest import make_planner, steps

SWITCHES_DOMAIN = """
(define (domain switches) (:requirements :fluents)
  (:predicates (a) (b) (wired))
  (:functions (x))
  (:action set-a :parameters () :precondition (wired) :effect (and (a) (increase (x) 1)))
  (:action set-b :parameters () :precondition (a) :effect (b)))
"""
SWITCHES_PROBLEM = """
(define (problem s) (:domain switches) (:init (wired) (= (x) 0)) (:goal (<= (x) 2)))
"""


def switches(side_constraints=None, **options):
    problem = load_problem_from_strings(SWITCHES_DOMAIN, SWITCHES_PROBLEM)
    planner = Planner(problem, PlannerOptions(**options), side_constraints)
    return planner, {f.name: f() for f in problem.fluents}


def drain(search):
    found = []
    while True:
        try:
            found.append(next(search))
        except StopIteration as end:
            return found, end.value


def test_each_outcome_is_found_once_in_the_fewest_happenings():
    planner, f = switches(upper_bound=4)
    found, end = drain(planner.solve_all([f["a"], f["b"]]))
    assert [r.happenings for r in found] == [1, 1, 2]
    assert end.plan is None and not end.timed_out and end.happenings_tried == [1, 2, 3, 4]


def test_numbers_are_part_of_an_outcome():
    planner, f = switches(upper_bound=4)
    assert len(drain(planner.solve_all([f["x"]]))[0]) == 3  # x ends on 0, 1 or 2


def test_forbidden_outcomes_are_not_reached():
    planner, f = switches(upper_bound=3)
    nothing = {f["a"]: False, f["b"]: False}
    found, _ = drain(planner.solve_all([f["a"], f["b"]], forbidden=[nothing]))
    assert len(found) == 2 and all(steps(r.plan) for r in found)


def test_without_a_fluent_that_varies_there_is_one_outcome():
    planner, f = switches(upper_bound=3)
    assert len(drain(planner.solve_all([f["wired"]]))[0]) == 1


def test_no_time_is_a_timeout():
    planner, f = switches(upper_bound=3, time_limit=0)
    found, end = drain(planner.solve_all([f["a"]]))
    assert not found and end.timed_out


def test_sequential_starts_one_action_at_a_happening():
    domain = """
    (define (domain two) (:predicates (p) (q))
      (:action a1 :parameters () :effect (p))
      (:action a2 :parameters () :effect (q)))
    """
    problem = "(define (problem t) (:domain two) (:init) (:goal (and (p) (q))))"
    assert make_planner(domain, problem).solve().happenings == 1
    assert make_planner(domain, problem, sequential=True).solve().happenings == 2


@pytest.mark.parametrize("smt2", [False, True])
def test_side_constraints_hold_of_the_plans_of_their_length_only(smt2):
    asked = []

    def even_and_changing(encoder, H):
        asked.append(H)
        x = encoder.g.functions[0]
        changes = encoder.value(x, H) != encoder.value(x, H - 1)
        return [changes, z3.BoolVal(H % 2 == 0)]

    planner, _ = switches(even_and_changing, upper_bound=4)
    if smt2:
        for H, answer in ((1, z3.unsat), (2, z3.sat), (3, z3.unsat)):
            solver = z3.Solver()
            solver.from_string(planner.to_smt2(H))
            assert solver.check() == answer
        assert asked == [1, 2, 3]
    result = planner.solve()
    assert result.happenings == 2
    assert steps(result.plan)[-1].name == "set-a"
    assert asked == ([1, 2, 3] if smt2 else [1, 2])
