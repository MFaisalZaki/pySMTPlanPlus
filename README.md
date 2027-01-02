# pysmtplan

**PDDL+ planning through compilation to SMT**, from Python.

`pysmtplan` is a reimplementation of [SMTPlan+](https://github.com/KCL-Planning/SMTPlan)
(Cashmore, Fox, Long and Magazzeni, *A Compilation of the Full PDDL+ Language into SMT*,
ICAPS 2016). It plans for hybrid domains with durative actions, numeric fluents, continuous
polynomial change, processes, events, timed initial literals and PDDL3 trajectory constraints by encoding a bounded number of
*happenings* into a non-linear real arithmetic SMT formula and asking z3 for a model.

Instead of the C++ tool chain of the original (VAL's parser, the Piranha computer algebra
system and the z3 C++ API) it is built on actively maintained libraries. The encoding is made by the
C++ core of [RanTanPlan](https://github.com/pyPMT/rantanplan), which is included here (see
[`pysmtplan/rantanplan`](pysmtplan/rantanplan/README.md)), or by an encoder in Python that
follows the original (see [Two engines](#two-engines)). The Python one uses:

| Concern | Original SMTPlan+ | pysmtplan |
| --- | --- | --- |
| PDDL+ parsing | VAL parser | [unified-planning](https://github.com/aiplan4eu/unified-planning) `PDDLReader` (processes, events, `#t` effects) |
| Grounding and static analysis | VAL instantiation + TIM | unified-planning `GrounderHelper`, `Simplifier`, `ExpressionQuantifiersRemover`, `FreeVarsExtractor` |
| Expression translation | hand-written visitors | unified-planning `DagWalker` |
| Plans | text | unified-planning `TimeTriggeredPlan`, written by `PDDLWriter` |
| Integration of continuous change | Piranha | [sympy](https://www.sympy.org) |
| SMT solving | z3 (C++), `qfnra-nlsat` tactic | [z3-solver](https://github.com/Z3Prover/z3), default solver with `qfnra-nlsat` fallback |

## Installation

```bash
pip install .            # or: pip install -e ".[dev]" for development
```

Python 3.10 or newer is required. The dependencies (`unified-planning`, `pyparsing`, `sympy`,
`z3-solver`) are pulled in automatically. The C++ engine is built on installation, which takes
a minute or two and needs a C++20 compiler. It is built against the newest `z3-solver`; if an
older one is installed, `pysmtplan` warns and runs in Python.

## Usage

### Command line

```bash
pysmtplan domain.pddl problem.pddl [options]
```

The options mirror the original binary:

| Option | Meaning |
| --- | --- |
| `--engine` | `auto` (default), `cpp` or `python`, see [Two engines](#two-engines) |
| `-l N` | begin iterative deepening at an encoding with `N` happenings (default 1) |
| `-u N` | stop iterative deepening after `N` happenings; `-1` for unlimited (default) |
| `-s N` | deepen with a step size of `N` (default 1) |
| `-c N` | bound the cascade of events and actions at one happening (default 2, minimum 2; Python engine only) |
| `-n` | do not solve; print the encoding for the lower bound in SMT-LIB 2 and exit |
| `-v` | print timings to stderr |
| `-d` | print the state trace of the model (events, running processes, fluent values) |
| `--epsilon E` | minimum gap between happenings (default `1/10`, as in the original) |
| `--solver` | `default` (z3's general solver, falling back to `qfnra-nlsat` on *unknown*) or `qfnra-nlsat` (the tactic the original uses) |
| `--flows` | `sum` (default, one guarded term per operator) or `cases` (the original's one implication per combination of running operators) |
| `--sequential` | start at most one action at each happening |
| `--undefined-numeric V` | give numeric fluents the problem leaves uninitialised the value `V` instead of leaving them unconstrained |
| `--timeout S` | overall time limit in seconds |
| `-o FILE` | also write the plan to `FILE` |

Example:

```bash
$ pysmtplan benchmarks/car_nodrag/car_domain_nodrag.pddl benchmarks/car_nodrag/car_prob01.pddl -u 10
0: (accelerate)
1: (decelerate)
31: (decelerate)
32: (stop)
```

Plans are written by unified-planning's `PDDLWriter`: one `time: (action args)` line per action,
followed by `[duration]` for durative actions.
The exit status is `0` when a plan was found, `1` when no plan exists within the bound, `2` on
an input error and `3` on a timeout.

### Python API

```python
from pysmtplan import Planner, PlannerOptions

planner = Planner.from_files("domain.pddl", "problem.pddl", PlannerOptions(upper_bound=10))
result = planner.solve()
if result.plan:
    print(planner.format_plan(result.plan))
    for start, action, duration in result.plan.timed_actions:
        print(start, action.action.name, action.actual_parameters, duration)
```

`result.plan` is a `unified_planning.plans.TimeTriggeredPlan` over the actions of the problem,
so it can be passed on to anything else that works with unified-planning plans.
`result.happenings` is the number of happenings of the encoding the plan was found in and, with
`PlannerOptions(debug=True)`, `result.trace` holds the state at each of them.

`Planner` also accepts a `unified_planning.model.Problem` directly, so problems can be built
programmatically. `planner.to_smt2(H)` returns the SMT-LIB 2 encoding for `H` happenings.

#### More than one plan

`solve_all` goes over the outcomes of a problem: the values that some ground fluents end on,
together. Each plan it finds forbids its outcome to the next ones, until none is left within the
upper bound.

```python
lit, alarm = problem.fluent("lit")(), problem.fluent("alarm")()
for result in planner.solve_all([lit, alarm]):
    print(planner.format_plan(result.plan))
```

#### Constraints of your own

What PDDL3 has no word for can be stated in z3 over the variables of the encoding, with
`Planner(problem, options, side_constraints=f)`. `f(encoder, H)` is called once for each number of
happenings `H` and returns what a plan of that length must satisfy. `encoder.value(fluent, n)` is
the value of a ground fluent after `n` happenings and `encoder.sta[a.id][h]` whether the ground
action `a` of `planner.ground.actions` starts at happening `h`:

```python
def ends_with_a_new_x(encoder, H):  # the last happening changes x
    return [encoder.value(x, H) != encoder.value(x, H - 1)]
```

## Two engines

Only the encoding differs: the search, `solve_all`, side constraints, `to_smt2` and the use of z3 are
the same. `planner.engine` says which engine runs, and `-v` prints why if it is not the C++ one.

`PlannerOptions(engine="auto")`, the default, takes the C++ engine but for:

* numeric fluents without an initial value (the Python engine leaves them unconstrained; with
  `--undefined-numeric V` the C++ one takes the problem);
* `debug` / `-d`, for the trace, and `--flows cases`;
* trajectory constraints in a problem without time, except `always` with `--sequential`;
* events together with change of degree 3 or more, like `generator_events`. The C++ engine takes them,
  but on the larger instances z3 needs minutes instead of a second;
* whatever else RanTanPlan refuses.

`engine="cpp"` raises `CppEngineError` where it cannot do what is asked, and `engine="python"` is the
encoder described below.

Without continuous time and with `--sequential`, the two find the same outcomes in the same number of
happenings, which the tests check on random problems. With actions in parallel they can disagree, now
and then, on whether two actions with conditional effects may share a happening. With continuous time
they differ where the original SMTPlan+ departs from PDDL+:

| | C++ | Python |
| --- | --- | --- |
| An event that an action enables | fires at the same instant | fires at the next happening |
| An action that interferes with a timed initial literal | at least `min_happening_gap` away from it | may be at its instant |
| A condition that changes and changes back between two happenings | needs a happening there | is missed |
| A timed initial literal or event | may take a happening of its own | is part of the next one |
| Cascades of events | as long as the problem needs | up to `cascade_bound` |

So a plan may need a few more happenings with the C++ engine: raise `-u` if none is found.

With the C++ engine `planner.ground` has only what can change: no action that can never apply, and no
fluent that no such action changes. `encoder.value` still gives the value of those fluents, and for
durative actions `encoder.end[a.id][h]` is whether `a` ends at happening `h`.

## How it works

Steps 2 to 4 are those of the Python engine; for the C++ one see RanTanPlan's
[developer docs](https://github.com/MFaisalZaki/RanTanPlan/tree/main/developer-docs).

1. **Parsing** (`pysmtplan.pddl`): the files are read with unified-planning's `PDDLReader`.
   Its grammar is stricter than VAL's, so a small, purely syntactic normalisation pass runs
   first, with the s-expressions matched by pyparsing: `? g` becomes `?g`, a single-bound
   `(<= ?duration e)` becomes `(and (>= ?duration 0) (<= ?duration e))`, and top-level domain
   structures are reordered so that actions precede `:process` and `:event` blocks. Disable it
   with `--no-normalize` / `PlannerOptions(normalize_pddl=False)`.
2. **Grounding** (`pysmtplan.grounding`): unified-planning's `Grounder` compiler does not handle
   processes, events or continuous effects, so operators are instantiated here from the pieces
   it is made of. `GrounderHelper` enumerates the parameter bindings, its simplifier folds the
   fluents that nothing ever modifies into constants, `ExpressionQuantifiersRemover` expands
   quantified conditions over the objects and operators whose conditions become `false` are
   dropped, like VAL's `filterOps` in the original.
3. **Algebra** (`pysmtplan.algebra`): for every numeric fluent with continuous effects and every
   combination of operators that may be running during an interval, the derivative is
   integrated symbolically with sympy, after substituting the flows of the fluents it depends
   on (so `dd/dt = v`, `dv/dt = a` yields `d0 + v0·t + a·t²/2`). The fluents are ordered with
   the standard library's `graphlib`; cyclic dependencies such as `dx/dt = x` are not
   polynomial in time and are rejected, as in the original.
4. **Encoding** (`pysmtplan.encoder`): the happening-based encoding of the paper. Each
   happening `h` has a time `t[h]`, a gap `d[h]`, and `B` state layers (the cascade bound):
   events fire at layers `0..B-2`, actions read layer `B-2` and write layer `B-1`, and the
   flows link layer `B-1` of one happening to layer 0 of the next. Explanatory frame axioms,
   the start/run/end bookkeeping of durative actions and processes, the boundary ("must")
   constraints that force a happening where an event or process condition changes sign, and
   timed initial literals follow the C++ encoder. The encoding is incremental: deepening adds
   happenings to the same solver and the goal is passed as an assumption.

   Continuous change can be encoded in two ways. `--flows cases` is the original's: one
   implication per combination of running operators, which is exponential in the number of
   operators changing a fluent. `--flows sum` (the default) writes the fluent after the
   interval as its value before plus one `If(running, term, 0)` per group of operators, which
   is the same polynomial arithmetic in a linear number of terms. The two flow encodings are
   checked against each other in the test suite.
   PDDL3 trajectory constraints (`:constraints` with `always`, `sometime`, `at-most-once`,
   `sometime-before` and `sometime-after`, also under `forall`) are part of the encoding; the
   original does not support them. They range over the state sequence of the plan, which is
   every cascade layer of every happening in order. `always` is asserted on each state. The
   others carry a memory along the sequence in auxiliary variables (for example "the condition
   has held before"), which keeps the encoding linear in the number of states and incremental.
   What a plan still owes when it ends (`sometime`, `sometime-after`) is required together with
   the goal.
   An effect under a condition takes place where its action does and the condition holds in the
   state the action reads, so conditional effects cost no extra actions. As in PDDL, an add
   wins over a delete of the same fluent; increases and decreases of one fluent add up.
5. **Search** (`pysmtplan.planner`): iterative deepening over the number of happenings, then
   extraction of a `TimeTriggeredPlan` from the z3 model.

Expressions are translated to sympy and to z3 by one unified-planning `DagWalker`
(`pysmtplan.expressions`) that writes arithmetic with Python operators, so both targets share it.

## Differences from the original

The first and the last of these hold for both engines.

* The default configuration is z3's general solver with the guarded-sum flow encoding. On the
  bundled benchmarks it is consistently faster than the original's `qfnra-nlsat` tactic with
  the case-split flows (for example 1s instead of 14s on `gen_events_prob04`, 0.2s instead of
  1.5s on `gen_linear_prob08`); the original configuration is available with
  `--solver qfnra-nlsat --flows cases`. The nlsat tactic is used automatically when the
  default solver answers *unknown*.

* Mutual exclusion covers every read/write conflict between two actions at the same happening
  (literal conditions against conflicting effects, numeric conditions or effect expressions
  against numeric effects, and two numeric effects on one fluent). The original only guards
  at-start literal conditions against at-start delete effects, which lets two concurrent
  `increase` effects on one fluent silently lose one update.
* Over-all literal conditions are also checked at the happening where the action ends, as the
  original already does for numeric over-all conditions.
* Event effects at cascade layer `b` write layer `b+1` for every cascade bound; the original
  hard-codes the last two layers, which is only correct for the default `-c 2`.
* Quality metrics (`:metric`) are parsed but ignored, as in the original: the planner returns
  the first plan found by iterative deepening.

## Limitations

* Universally quantified effects, timed goals, and conditions on continuous effects or timed
  initial literals are rejected with `UnsupportedFeatureError`. Disjunctive and quantified conditions are fine.
* In the Python engine, trajectory constraints are checked on the states at the happenings, like over-all
  conditions, not at every instant of the continuous change between two happenings. A
  numeric `always` condition that is violated and restored strictly between two happenings
  is therefore not detected (this needs non-monotonic change or a disjunctive condition).
  The timed operators of PDDL3 (`within`, `always-within`, `hold-during`, `hold-after`) and
  preferences are not available: the unified-planning reader does not parse them.
* `?duration` may appear in duration constraints but not inside effect expressions, and a
  duration constraint must be `=` or a two-sided interval (a lone `<=` bound is rewritten by
  the normaliser; a lone `>=` bound is not). Both are restrictions of the unified-planning
  reader.
* Continuous change must be polynomial in time.
* Numeric fluents without an initial value are left unconstrained, with a warning (the
  original behaves the same way; the `generator_events` benchmark relies on it). Such free
  variables make the SMT problem much harder: `gen_events_prob05` times out after minutes
  as shipped but solves in seconds with `--undefined-numeric 0`.
* The Python encoding inherits the semantics of the original: an event enabled by the effects of an
  action fires at the next happening, not instantaneously.

## Benchmarks

`benchmarks/` contains the PDDL+ benchmark domains distributed with SMTPlan+ (see
[`benchmarks/README.md`](benchmarks/README.md)). With the default configuration and an
8-happening bound, every `car_nodrag`, `generator_linear`, `generator_nonlinear` and
`generator_toricelli` instance solves in at most a few seconds on a laptop, and so do the
`generator_events` instances with up to four tanks. The larger event instances leave `ptime`
uninitialised (see Limitations) and need `--undefined-numeric 0` to solve quickly.

## Development

```bash
pip install -e ".[dev]"
pytest             # unit tests, benchmark plans validated by small simulators, CLI tests
pytest --engine python   # the same with the Python engine
ruff check . && ruff format --check .
```
