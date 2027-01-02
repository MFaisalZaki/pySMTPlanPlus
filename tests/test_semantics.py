"""End-to-end checks of the encoding on small hand-written PDDL+ problems."""

from fractions import Fraction

import pytest

from pysmtplan import UnsupportedFeatureError

from .conftest import make_planner, steps

CHAIN_DOMAIN = """
(define (domain chain)
  (:predicates (p) (q))
  (:action a1 :parameters () :effect (p))
  (:action a2 :parameters () :precondition (p) :effect (q)))
"""


def test_reads_and_writes_are_separated_by_happenings():
    planner = make_planner(
        CHAIN_DOMAIN, "(define (problem c) (:domain chain) (:init) (:goal (q)))", upper_bound=4
    )
    result = planner.solve()
    assert result.plan is not None
    assert result.happenings == 2
    assert [s.name for s in steps(result.plan)] == ["a1", "a2"]
    assert steps(result.plan)[0].time < steps(result.plan)[1].time


def test_unsolvable_problem_reports_no_plan():
    planner = make_planner(
        CHAIN_DOMAIN,
        "(define (problem c) (:domain chain) (:init) (:goal (and (q) (not (p)))))",
        upper_bound=3,
    )
    result = planner.solve()
    assert result.plan is None and result.happenings_tried == [1, 2, 3]


NUMERIC_DOMAIN = """
(define (domain numeric) (:requirements :fluents)
  (:functions (x))
  (:action inc :parameters () :precondition (< (x) 10) :effect (increase (x) 4))
  (:action reset :parameters () :precondition (>= (x) 8) :effect (assign (x) 0)))
"""


def test_numeric_effects_are_not_lost_when_concurrent():
    planner = make_planner(
        NUMERIC_DOMAIN,
        "(define (problem n) (:domain numeric) (:init (= (x) 0)) (:goal (= (x) 8)))",
        upper_bound=4,
    )
    result = planner.solve()
    assert result.plan is not None
    assert [s.name for s in steps(result.plan)] == ["inc", "inc"]
    assert result.happenings == 2  # two increases cannot share a happening


DURATIVE_DOMAIN = """
(define (domain dur) (:requirements :durative-actions :fluents)
  (:predicates (done) (busy))
  (:functions (level))
  (:durative-action work :parameters () :duration (= ?duration 5)
    :condition (and (at start (not (busy))) (over all (<= (level) 20)))
    :effect (and (at start (busy)) (increase (level) (* #t 2)) (at end (done)) (at end (not (busy))))))
"""


def test_durative_action_effects_and_continuous_change():
    planner = make_planner(
        DURATIVE_DOMAIN,
        "(define (problem d) (:domain dur) (:init (= (level) 3)) (:goal (and (done) (= (level) 13))))",
        upper_bound=4,
        debug=True,
    )
    result = planner.solve()
    assert result.plan is not None
    assert result.happenings == 2
    (step,) = steps(result.plan)
    assert step.name == "work" and step.duration == 5 and step.time == 0
    assert step.time + step.duration == 5
    values = dict(result.trace[-1].values)
    assert values["level"] == 13


def test_over_all_condition_bounds_the_plan():
    # level would exceed 20 during a second run, so only one 'work' fits
    planner = make_planner(
        DURATIVE_DOMAIN,
        "(define (problem d) (:domain dur) (:init (= (level) 12)) (:goal (and (done) (>= (level) 30))))",
        upper_bound=5,
    )
    assert planner.solve().plan is None


TIL_DOMAIN = """
(define (domain til) (:requirements :timed-initial-literals)
  (:predicates (open) (inside))
  (:action enter :parameters () :precondition (open) :effect (inside)))
"""


def test_timed_initial_literal_delays_the_action():
    planner = make_planner(
        TIL_DOMAIN,
        "(define (problem t) (:domain til) (:init (at 5 (open))) (:goal (inside)))",
        upper_bound=4,
    )
    result = planner.solve()
    assert result.plan is not None
    (step,) = steps(result.plan)
    if planner.engine == "cpp":  # an action interfering with the literal is not at its instant
        assert step.time >= 5 + planner.options.min_happening_gap
    else:
        assert step.time == Fraction(5)


EVENT_DOMAIN = """
(define (domain ev) (:requirements :time :fluents)
  (:predicates (on) (full))
  (:functions (x))
  (:action switch :parameters () :precondition (not (on)) :effect (on))
  (:process fill :parameters () :precondition (on) :effect (increase (x) (* #t 2)))
  (:event overflow :parameters () :precondition (and (on) (>= (x) 10)) :effect (and (full) (not (on)))))
"""


def test_event_fires_exactly_when_its_condition_becomes_true():
    planner = make_planner(
        EVENT_DOMAIN,
        "(define (problem e) (:domain ev) (:init (= (x) 0)) (:goal (full)))",
        upper_bound=4,
        debug=True,
    )
    result = planner.solve()
    assert result.plan is not None
    switch = steps(result.plan)[0]
    assert switch.name == "switch"
    fired = [t for t in result.trace if t.events]
    assert len(fired) == 1
    assert fired[0].time - switch.time == 5  # x grows at rate 2 from 0 to 10
    final = result.trace[-1]
    assert "full" in final.literals and "on" not in final.literals
    assert dict(final.values)["x"] == 10


def test_process_stops_when_its_precondition_fails():
    domain = """
    (define (domain proc) (:requirements :time :fluents)
      (:predicates (on))
      (:functions (x))
      (:action start :parameters () :precondition (not (on)) :effect (on))
      (:process run :parameters () :precondition (and (on) (< (x) 4)) :effect (increase (x) (* #t 1))))
    """
    planner = make_planner(
        domain,
        "(define (problem p) (:domain proc) (:init (= (x) 0)) (:goal (>= (x) 4)))",
        upper_bound=4,
        debug=True,
    )
    result = planner.solve()
    assert result.plan is not None
    assert dict(result.trace[-1].values)["x"] == 4
    assert [s.time for s in steps(result.plan)] == [0]  # the action starts the process at time 0
    assert result.trace[-1].time == 4


def test_smt2_export_contains_the_goal():
    planner = make_planner(CHAIN_DOMAIN, "(define (problem c) (:domain chain) (:init) (:goal (q)))")
    text = planner.to_smt2(2)
    assert "(check-sat)" in text and "goal@2" in text


@pytest.mark.parametrize(
    "domain, problem",
    [
        (EVENT_DOMAIN, "(define (problem e) (:domain ev) (:init (= (x) 0)) (:goal (full)))"),
        (
            DURATIVE_DOMAIN,
            "(define (problem d) (:domain dur) (:init (= (level) 3)) (:goal (and (done) (= (level) 13))))",
        ),
    ],
)
def test_flow_encodings_agree(domain, problem):
    """The guarded-sum flows and the original case split describe the same dynamics."""
    traces = {}
    for encoding in ("sum", "cases"):
        planner = make_planner(domain, problem, upper_bound=4, debug=True, flow_encoding=encoding)
        result = planner.solve()
        assert result.plan is not None
        traces[encoding] = [(t.time, dict(t.values)) for t in result.trace]
    assert traces["sum"] == traces["cases"]


UNDEFINED_DOMAIN = """
(define (domain undef) (:requirements :fluents)
  (:functions (x) (y) (k))
  (:action add :parameters () :precondition () :effect (and (increase (x) (y)) (assign (y) (k)))))
"""


def test_undefined_static_fluent_is_an_error_without_a_default():
    problem = "(define (problem u) (:domain undef) (:init (= (x) 1)) (:goal (= (x) 1)))"
    with pytest.raises(UnsupportedFeatureError, match="static fluent k"):
        make_planner(UNDEFINED_DOMAIN, problem)


def test_undefined_numeric_fluents_warn_or_take_the_default():
    problem = "(define (problem u) (:domain undef) (:init (= (x) 1) (= (k) 2)) (:goal (= (x) 1)))"
    with pytest.warns(UserWarning, match="unconstrained: y"):
        free = make_planner(UNDEFINED_DOMAIN, problem, upper_bound=2, debug=True)
    result = free.solve()
    assert result.plan is not None and result.happenings == 1
    fixed = make_planner(
        UNDEFINED_DOMAIN, problem, upper_bound=2, debug=True, undefined_numeric_default=3
    )
    result = fixed.solve()
    assert result.plan is not None and dict(result.trace[0].values)["y"] == 3
    # with both x and the static k undefined, the default covers them too
    problem = "(define (problem u) (:domain undef) (:init) (:goal (= (x) 5)))"
    both = make_planner(UNDEFINED_DOMAIN, problem, upper_bound=3, undefined_numeric_default=5)
    result = both.solve()
    assert result.plan is not None and result.happenings == 1


def test_quantified_conditions_are_expanded_over_the_objects():
    domain = """
    (define (domain q) (:requirements :typing)
      (:types t)
      (:predicates (p ?x - t) (g))
      (:action mark :parameters (?x - t) :precondition (not (p ?x)) :effect (p ?x))
      (:action finish :parameters () :precondition (forall (?x - t) (p ?x)) :effect (g)))
    """
    problem = "(define (problem q1) (:domain q) (:objects o1 o2 - t) (:init) (:goal (g)))"
    result = make_planner(domain, problem, upper_bound=4).solve()
    assert sorted(s.name for s in steps(result.plan)) == ["finish", "mark", "mark"]
    assert [str(a) for _, a, _ in result.plan.timed_actions][-1] == "finish"


TRAJECTORY_DOMAIN = """
(define (domain traj) (:requirements :constraints)
  (:predicates (p) (q) (r) (g))
  (:action set-p :parameters () :precondition (not (p)) :effect (p))
  (:action clear-p :parameters () :precondition (p) :effect (and (not (p)) (r)))
  (:action set-q :parameters () :precondition () :effect (q))
  (:action finish :parameters () :precondition () :effect (g)))
"""


def _trajectory(goal, constraints, **options):
    problem = (
        f"(define (problem t) (:domain traj) (:init) (:goal {goal}) (:constraints {constraints}))"
    )
    options.setdefault("upper_bound", 5)
    plan = make_planner(TRAJECTORY_DOMAIN, problem, **options).solve().plan
    return None if plan is None else steps(plan)


def test_always_constraint_forbids_states():
    assert _trajectory("(r)", "(always (not (q)))") is not None
    assert _trajectory("(r)", "(always (not (p)))") is None  # r needs p to hold first


def test_sometime_constraint_adds_an_obligation():
    plan = _trajectory("(g)", "(sometime (q))")
    assert sorted(s.name for s in plan) == ["finish", "set-q"]


def test_sometime_before_needs_a_strictly_earlier_state():
    plan = _trajectory("(g)", "(sometime-before (g) (q))")
    assert [s.name for s in plan] == ["set-q", "finish"]
    assert plan[0].time < plan[1].time


def test_sometime_after_is_owed_at_the_end_of_the_plan():
    plan = _trajectory("(p)", "(sometime-after (p) (q))")
    assert sorted(s.name for s in plan) == ["set-p", "set-q"]
    # q may come with p, but q going away again would leave the obligation open
    plan = _trajectory("(g)", "(and (sometime (p)) (sometime-after (p) (r)))")
    names = [s.name for s in plan]
    assert names.index("set-p") < names.index("clear-p")


def test_at_most_once_forbids_a_second_period():
    # reaching (and (p) (r)) takes p, then not p (clear-p gives r), then p again
    assert _trajectory("(and (p) (r))", "(sometime (r))") is not None
    assert _trajectory("(and (p) (r))", "(at-most-once (p))") is None
    assert _trajectory("(r)", "(at-most-once (p))") is not None


@pytest.mark.parametrize("cascade", [2, 3])
def test_trajectory_constraints_hold_for_every_cascade_bound(cascade):
    plan = _trajectory(
        "(g)", "(and (sometime-before (g) (q)) (sometime (r)))", cascade_bound=cascade
    )
    names = [s.name for s in plan]
    assert names.index("set-q") < names.index("finish") and "clear-p" in names


def test_trajectory_constraint_over_a_process():
    domain = """
    (define (domain heat) (:requirements :time :fluents :constraints)
      (:predicates (on))
      (:functions (temp))
      (:action switch-on :parameters () :precondition (not (on)) :effect (on))
      (:action switch-off :parameters () :precondition (on) :effect (not (on)))
      (:process heating :parameters () :precondition (on) :effect (increase (temp) (* #t 2))))
    """
    problem = """
    (define (problem h) (:domain heat) (:init (= (temp) 0)) (:goal (not (on)))
      (:constraints (and (sometime (>= (temp) 10)) (always (<= (temp) 12)))))
    """
    result = make_planner(domain, problem, upper_bound=4, debug=True).solve()
    on, off = steps(result.plan)
    assert (on.name, off.name) == ("switch-on", "switch-off")
    assert 5 <= off.time - on.time <= 6  # temp rises at rate 2 and must end in [10, 12]
