from fractions import Fraction

import pytest

from pysmtplan import UnsupportedFeatureError, load_problem, load_problem_from_strings
from pysmtplan.grounding import ground

from .conftest import benchmark

MOVE_DOMAIN = """
(define (domain move)
  (:requirements :typing :fluents)
  (:types place)
  (:predicates (at ?p - place) (link ?a ?b - place))
  (:functions (cost ?a ?b - place) (fuel))
  (:action move :parameters (?a ?b - place)
    :precondition (and (at ?a) (link ?a ?b) (>= (fuel) (cost ?a ?b)))
    :effect (and (not (at ?a)) (at ?b) (decrease (fuel) (cost ?a ?b)))))
"""

MOVE_PROBLEM = """
(define (problem move1) (:domain move)
  (:objects a b c - place)
  (:init (at a) (link a b) (link b c) (= (cost a b) 2) (= (cost b c) 3) (= (fuel) 10))
  (:goal (at c)))
"""


def test_static_fluents_are_folded_and_inapplicable_operators_dropped():
    g = ground(load_problem_from_strings(MOVE_DOMAIN, MOVE_PROBLEM))
    labels = sorted(op.label for op in g.actions)
    assert labels == ["(move a b)", "(move b c)"]
    assert [str(f) for f in g.functions] == ["fuel"]
    assert [str(f) for f in g.literals] == ["at(a)", "at(b)", "at(c)"]  # link is static
    move_ab = next(op for op in g.actions if op.label == "(move a b)")
    assert [str(c) for c in move_ab.preconditions] == ["at(a)", "(2 <= fuel)"]
    effect = next(e for e in move_ab.effects if not e.is_boolean)
    assert str(effect.value) == "2"
    assert g.initial_values == {g.functions[0]: Fraction(10)}


def test_timed_initial_literals_are_grouped_by_time():
    domain = """
    (define (domain til) (:requirements :timed-initial-literals)
      (:predicates (p) (q) (r))
      (:action a :parameters () :precondition (p) :effect (r)))
    """
    problem = """
    (define (problem t1) (:domain til)
      (:init (at 5 (p)) (at 5 (q)) (at 7.5 (not (p))))
      (:goal (r)))
    """
    g = ground(load_problem_from_strings(domain, problem))
    assert [t.time for t in g.tils] == [Fraction(5), Fraction(15, 2)]
    assert sorted(str(e.fluent) for e in g.tils[0].effects) == ["p", "q"]
    assert g.tils[1].effects[0].is_delete


def test_durative_action_parts():
    g = ground(
        load_problem(
            *benchmark("generator_linear", "gen_linear_domain.pddl", "gen_linear_prob01.pddl")
        )
    )
    refuel = next(d for d in g.durative_actions if d.name == "refuel")
    assert str(refuel.duration_lower) == "10" and str(refuel.duration_upper) == "10"
    assert [str(c) for c in refuel.start_conditions] == ["available(tank1)"]
    assert [str(c) for c in refuel.overall_conditions] == ["(fuellevel(gen) < 1000)"]
    assert len(refuel.start_effects) == 2 and len(refuel.end_effects) == 1
    assert [e.is_continuous for e in refuel.continuous_effects] == [True]


def test_processes_and_events():
    g = ground(load_problem(*benchmark("car_nodrag", "car_domain_nodrag.pddl", "car_prob01.pddl")))
    assert [p.label for p in g.processes] == ["(moving)"]
    assert [e.label for e in g.events] == ["(engineexplode)"]
    assert all(e.is_continuous for e in g.processes[0].effects)


def test_quantified_effects_are_rejected():
    domain = """
    (define (domain fe) (:requirements :typing :conditional-effects)
      (:types thing)
      (:predicates (p) (q ?t - thing))
      (:action a :parameters () :precondition (p) :effect (forall (?t - thing) (q ?t))))
    """
    problem = "(define (problem f1) (:domain fe) (:objects t - thing) (:init (p)) (:goal (q t)))"
    with pytest.raises(UnsupportedFeatureError):
        ground(load_problem_from_strings(domain, problem))
