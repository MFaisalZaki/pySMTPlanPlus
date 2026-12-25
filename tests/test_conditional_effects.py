"""Conditional effects, against unified-planning's simulator."""

from itertools import product
from random import Random

import pytest
from unified_planning.engines.sequential_simulator import UPSequentialSimulator
from unified_planning.shortcuts import (
    And,
    DurativeAction,
    EndTiming,
    FixedDuration,
    Fluent,
    InstantaneousAction,
    Int,
    IntType,
    Not,
    Or,
    Problem,
)

from pysmtplan import Planner, PlannerOptions

from .conftest import make_planner, steps

LAMP_DOMAIN = """
(define (domain lamp) (:requirements :conditional-effects :fluents :negative-preconditions)
  (:predicates (on) (broken) (done))
  (:functions (uses))
  (:action press :parameters ()
    :effect (and (when (not (on)) (on)) (when (on) (not (on)))
                 (increase (uses) 1) (when (broken) (increase (uses) 2))))
  (:action break :parameters () :precondition (on) :effect (broken))
  (:action finish :parameters () :precondition (and (broken) (not (on))) :effect (done)))
"""


@pytest.mark.parametrize("sequential", [False, True])
def test_an_effect_takes_place_under_its_condition(sequential):
    problem = "(define (problem l) (:domain lamp) (:init (= (uses) 0)) (:goal {}))"
    options = {"upper_bound": 5, "sequential": sequential}
    result = make_planner(LAMP_DOMAIN, problem.format("(done)"), **options).solve()
    assert [s.name for s in steps(result.plan)] == ["press", "break", "press", "finish"]
    # the second press counts for three: the changes of one fluent add up
    goal = "(and (done) (= (uses) {}))"
    assert make_planner(LAMP_DOMAIN, problem.format(goal.format(4)), **options).solve().found
    assert not make_planner(LAMP_DOMAIN, problem.format(goal.format(2)), **options).solve().found


def test_a_durative_action_has_conditional_effects():
    problem = Problem("durative")
    p, q = Fluent("p"), Fluent("q")
    for fluent in (p, q):
        problem.add_fluent(fluent, default_initial_value=False)
    work = DurativeAction("work")
    work.set_duration_constraint(FixedDuration(Int(5)))
    work.add_effect(EndTiming(), q, True, p)
    set_p = InstantaneousAction("set_p")
    set_p.add_effect(p, True)
    problem.add_actions([work, set_p])
    problem.add_goal(q)
    plan = Planner(problem, PlannerOptions(upper_bound=4)).solve().plan
    assert sorted(s.name for s in steps(plan)) == ["set_p", "work"]
    ends = {s.name: s.time + (s.duration or 0) for s in steps(plan)}
    assert ends["set_p"] < ends["work"]


def random_problem(random: Random) -> Problem:
    """A few actions that write booleans and a number under random conditions."""
    problem = Problem("random")
    booleans = [Fluent(name) for name in "abc"]
    number = Fluent("n", IntType())
    for fluent in booleans:
        problem.add_fluent(fluent, default_initial_value=random.random() < 0.3)
    problem.add_fluent(number, default_initial_value=0)

    def literal():
        fluent = random.choice(booleans)
        return fluent() if random.random() < 0.5 else Not(fluent)

    def condition():
        return random.choice(
            [literal, lambda: And(literal(), literal()), lambda: Or(literal(), literal())]
        )()

    for i in range(3):
        action = InstantaneousAction(f"act{i}")
        if random.random() < 0.5:
            action.add_precondition(literal())
        for fluent in random.sample(booleans, 2):
            value = random.choice([True, False, literal()])
            action.add_effect(fluent, value, condition())
        action.add_increase_effect(number, random.randint(1, 2), condition())
        if random.random() < 0.5:
            action.add_decrease_effect(number, 1, condition())
        problem.add_action(action)
    return problem


@pytest.mark.parametrize("seed", range(25))
@pytest.mark.parametrize("sequential", [False, True])
def test_outcomes_are_those_of_the_simulator(seed, sequential):
    problem = random_problem(Random(seed))
    fluents = [f() for f in problem.fluents]
    length = 3
    simulator = UPSequentialSimulator(problem)
    reached = set()
    for n in range(1, length + 1):
        for names in product(problem.actions, repeat=n):
            state = simulator.get_initial_state()
            for action in names:
                state = simulator.apply(state, action, ())
                if state is None:
                    break
            else:
                reached.add(tuple(state.get_value(f).constant_value() for f in fluents))
    options = PlannerOptions(upper_bound=length, sequential=sequential)
    planner = Planner(problem, options)
    found = []
    for result in planner.solve_all(fluents):
        # actions of one happening do not interfere: any order gives the same end
        state = simulator.get_initial_state()
        for step in result.plan.timed_actions:
            state = simulator.apply(state, step[1].action, ())
            assert state is not None
        found.append(tuple(state.get_value(f).constant_value() for f in fluents))
    assert len(found) == len(set(found))
    initial = tuple(problem.initial_value(f).constant_value() for f in fluents)
    if sequential:
        # a happening may be idle, so doing nothing is an outcome as well
        assert set(found) == reached | {initial}
    else:
        assert set(found) >= reached | {initial}
