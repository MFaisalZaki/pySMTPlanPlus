"""What becomes true between two happenings must not go unnoticed."""

from fractions import Fraction

from .conftest import make_planner, steps

# y(t) = (t - 4)(t - 6) = 24 - 10t + t^2: positive at 0 and at 10, negative around 5
DIP = """
(define (domain dip)
  (:requirements :typing :fluents :time :negative-preconditions :durative-actions)
  (:predicates (crashed) (done))
  (:functions (y) (v) (clock))
  (:process fall :parameters () :precondition ()
    :effect (and (increase (y) (* #t (v)))
                 (increase (v) (* #t 2))
                 (increase (clock) (* #t 1))))
  %s)
"""
DIP_PROBLEM = """
(define (problem dip1) (:domain dip)
  (:init (= (y) 24) (= (v) -10) (= (clock) 0))
  (:goal (done)))
"""
CRASH = """
  (:event crash :parameters ()
    :precondition (and (<= (y) 0) (not (crashed))) :effect (crashed))
  (:action finish :parameters ()
    :precondition (and (>= (clock) %d) (not (crashed))) :effect (done))
"""


def solve(domain, problem=DIP_PROBLEM, upper_bound=6):
    return make_planner(domain, problem, upper_bound=upper_bound).solve()


def test_an_event_in_a_dip_is_not_missed():
    result = solve(DIP % (CRASH % 10))
    assert result.plan is None and not result.timed_out


def test_a_plan_that_ends_before_the_dip_is_found():
    result = solve(DIP % (CRASH % 3))
    (finish,) = steps(result.plan)
    assert 3 <= finish.time < 4


def test_an_over_all_condition_in_a_dip_is_checked():
    action = """
  (:durative-action hold :parameters () :duration (= ?duration %d)
    :condition (over all (>= (y) 0)) :effect (at end (done)))"""
    result = solve(DIP % (action % 10))
    # not across the dip, but after it
    (hold,) = steps(result.plan)
    assert hold.time >= 6
    (hold,) = steps(solve(DIP % (action % 3)).plan)
    assert hold.time + 3 <= 4 or hold.time >= 6


def test_a_process_that_starts_between_happenings_is_not_missed():
    # the tank leaks once the pressure reaches 5, so at 10 the level is 5, not 10
    domain = """
(define (domain leak) (:requirements :typing :fluents :time)
  (:predicates (done))
  (:functions (pressure) (level))
  (:process heat :parameters () :precondition ()
    :effect (increase (pressure) (* #t 1)))
  (:process leak :parameters () :precondition (>= (pressure) 5)
    :effect (decrease (level) (* #t 1)))
  (:action finish :parameters ()
    :precondition (and (= (pressure) 10) (= (level) %d)) :effect (done)))
"""
    problem = """
(define (problem leak1) (:domain leak)
  (:init (= (pressure) 0) (= (level) 10)) (:goal (done)))
"""
    assert solve(domain % 10, problem).plan is None
    (finish,) = steps(solve(domain % 5, problem).plan)
    assert finish.time == Fraction(10)
