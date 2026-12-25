import re

import pytest

from pysmtplan import PDDLLoadError, load_problem, load_problem_from_strings
from pysmtplan.pddl import (
    collapse_variable_spaces,
    normalize_domain_text,
    reorder_domain_structures,
    rewrite_single_bound_durations,
)

from .conftest import BENCHMARKS


def test_comments_and_line_endings_do_not_confuse_the_reordering():
    text = (
        "(define (domain d)\r\n ; comment (with an open paren\r\n (:predicates (p))\r\n"
        " (:event e :parameters () :precondition (p) :effect (not (p))) ; trailing )\r\n"
        " (:action a :parameters () :precondition (p) ; inside (\r\n :effect (not (p)))\r\n)"
    )
    keywords = re.findall(r"\(:([a-z-]+)", reorder_domain_structures(text))
    assert keywords == ["predicates", "action", "event"]
    assert load_problem_from_strings(
        text, "(define (problem p) (:domain d) (:init (p)) (:goal (p)))"
    ).events


def test_collapse_variable_spaces():
    assert collapse_variable_spaces("(? g - gen ?t - tank) (= ? duration 3)") == (
        "(?g - gen ?t - tank) (= ?duration 3)"
    )


def test_rewrite_single_bound_duration():
    text = ":duration (<= ?duration (* (/ 1 (flow ?t)) (vol ?t))) :condition (p)"
    assert rewrite_single_bound_durations(text) == (
        ":duration (and (>= ?duration 0) (<= ?duration (* (/ 1 (flow ?t)) (vol ?t)))) :condition (p)"
    )
    untouched = ":duration (= ?duration 4)"
    assert rewrite_single_bound_durations(untouched) == untouched


def test_reorder_domain_structures_puts_actions_first():
    text = """(define (domain d)
(:requirements :time)
(:predicates (p))
(:process pr :parameters () :precondition (p) :effect (increase (x) (* #t 1)))
(:action a :parameters () :precondition (p) :effect (not (p)))
(:event e :parameters () :precondition (p) :effect (not (p)))
(:durative-action da :parameters () :duration (= ?duration 1) :condition (at start (p)) :effect (at end (p)))
)"""
    ordered = reorder_domain_structures(text)
    keywords = re.findall(r"\(:([a-z-]+)", ordered)
    assert keywords == [
        "requirements",
        "predicates",
        "action",
        "durative-action",
        "process",
        "event",
    ]


@pytest.mark.parametrize(
    "group, domain, problem",
    [
        ("car_nodrag", "car_domain_nodrag.pddl", "car_prob01.pddl"),
        ("generator_events", "gen_events_domain.pddl", "gen_events_prob01.pddl"),
        ("generator_linear", "gen_linear_domain.pddl", "gen_linear_prob01.pddl"),
        ("generator_nonlinear", "gen_nonlinear_domain.pddl", "gen_nonlinear_prob01.pddl"),
        ("generator_toricelli", "gen_toricelli_domain.pddl", "gen_toricelli_prob01.pddl"),
    ],
)
def test_benchmark_domains_load(group, domain, problem):
    prob = load_problem(BENCHMARKS / group / domain, BENCHMARKS / group / problem)
    assert prob.actions


def test_car_domain_needs_normalisation():
    domain = (BENCHMARKS / "car_nodrag" / "car_domain_nodrag.pddl").read_text()
    problem = (BENCHMARKS / "car_nodrag" / "car_prob01.pddl").read_text()
    with pytest.raises(PDDLLoadError):
        load_problem_from_strings(domain, problem, normalize=False)
    assert load_problem_from_strings(domain, problem).processes


def test_normalize_is_idempotent():
    domain = (BENCHMARKS / "generator_toricelli" / "gen_toricelli_domain.pddl").read_text()
    once = normalize_domain_text(domain)
    assert normalize_domain_text(once) == once
