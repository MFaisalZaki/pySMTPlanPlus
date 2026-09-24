import pytest
import sympy

from pysmtplan import AlgebraError, load_problem, load_problem_from_strings
from pysmtplan.algebra import Algebraist, sympy_to_callable_terms
from pysmtplan.grounding import ground

from .conftest import benchmark


def _algebra(group, domain, problem):
    g = ground(load_problem(*benchmark(group, domain, problem)))
    return g, Algebraist(g)


def test_car_flows_integrate_the_cascade():
    g, alg = _algebra("car_nodrag", "car_domain_nodrag.pddl", "car_prob01.pddl")
    fid = {str(f): i for i, f in enumerate(g.functions)}
    a, d, v, t = alg.symbols[fid["a"]], alg.symbols[fid["d"]], alg.symbols[fid["v"]], alg.t
    (flow_v,) = alg.flows[fid["v"]]
    (flow_d,) = alg.flows[fid["d"]]
    moving = g.processes[0].id
    assert dict(flow_v.condition) == {moving: True}
    assert sympy.simplify(flow_v.polynomial - (v + a * t)) == 0
    assert sympy.simplify(flow_d.polynomial - (d + v * t + a * t**2 / 2)) == 0
    assert not alg.has_flows(fid["a"])


def test_linear_generator_enumerates_operator_combinations():
    g, alg = _algebra("generator_linear", "gen_linear_domain.pddl", "gen_linear_prob02.pddl")
    (fuel,) = g.functions
    flows = alg.flows[0]
    assert len(flows) == 7  # every non-empty subset of {generate, refuel1, refuel2}
    generate = next(d.id for d in g.durative_actions if d.name == "generate")
    refuels = [d.id for d in g.durative_actions if d.name == "refuel"]
    both = next(f for f in flows if all(f.condition[r] for r in refuels) and f.condition[generate])
    assert sympy.simplify(both.polynomial - (alg.symbols[0] + 3 * alg.t)) == 0


def test_polynomial_terms_are_rational():
    terms = sympy_to_callable_terms(sympy.Rational(1, 3) * sympy.Symbol("t") ** 2 + 2)
    assert sorted(str(c) for c, _ in terms) == ["1/3", "2"]


def test_cyclic_dependency_is_rejected():
    domain = """
    (define (domain exp) (:requirements :time :fluents)
      (:predicates (on))
      (:functions (x))
      (:process grow :parameters () :precondition (on) :effect (increase (x) (* #t (x)))))
    """
    problem = "(define (problem e1) (:domain exp) (:init (on) (= (x) 1)) (:goal (>= (x) 2)))"
    with pytest.raises(AlgebraError, match="cyclic"):
        Algebraist(ground(load_problem_from_strings(domain, problem)))
