# pysmtplan

**PDDL+ planning through compilation to SMT**, in Python.

`pysmtplan` is a reimplementation of [SMTPlan+](https://github.com/KCL-Planning/SMTPlan)
(Cashmore, Fox, Long and Magazzeni, *A Compilation of the Full PDDL+ Language into SMT*,
ICAPS 2016). It plans for hybrid domains with durative actions, numeric fluents, continuous
polynomial change, processes, events and timed initial literals by encoding a bounded number of
*happenings* into a non-linear real arithmetic SMT formula and asking z3 for a model.

Instead of the C++ tool chain of the original (VAL's parser, the Piranha computer algebra
system and the z3 C++ API) it is built entirely on actively maintained Python libraries:

| Concern | Original SMTPlan+ | pysmtplan |
| --- | --- | --- |
| PDDL+ parsing and grounding support | VAL parser + TIM | [unified-planning](https://github.com/aiplan4eu/unified-planning) `PDDLReader` (processes, events, `#t` effects) |
| Integration of continuous change | Piranha | [sympy](https://www.sympy.org) |
| SMT solving | z3 (C++) | [z3-solver](https://github.com/Z3Prover/z3) (`qfnra-nlsat`) |

## Installation

```bash
pip install .            # or: pip install -e ".[dev]" for development
```

Python 3.10 or newer is required. The dependencies (`unified-planning`, `sympy`, `z3-solver`)
are pulled in automatically.

## Usage

### Command line

```bash
pysmtplan domain.pddl problem.pddl [options]
```

The options mirror the original binary:

| Option | Meaning |
| --- | --- |
| `-l N` | begin iterative deepening at an encoding with `N` happenings (default 1) |
| `-u N` | stop iterative deepening after `N` happenings; `-1` for unlimited (default) |
| `-s N` | deepen with a step size of `N` (default 1) |
| `-c N` | bound the cascade of events and actions at one happening (default 2, minimum 2) |
| `-n` | do not solve; print the encoding for the lower bound in SMT-LIB 2 and exit |
| `-v` | print timings to stderr |
| `-d` | print the state trace of the model (events, running processes, fluent values) |
| `--epsilon E` | minimum gap between happenings (default `1/10`, as in the original) |
| `--solver` | `qfnra-nlsat` (default) or z3's `default` solver |
| `--timeout S` | overall time limit in seconds |
| `-o FILE` | also write the plan to `FILE` |

Example:

```bash
$ pysmtplan benchmarks/car_nodrag/car_domain_nodrag.pddl benchmarks/car_nodrag/car_prob01.pddl -u 10
0.0: (accelerate)
1.0: (decelerate)
31.0: (decelerate)
32.0: (stop)
```

Durative actions are printed as `time: (action args) [duration]`, the format accepted by VAL.
The exit status is `0` when a plan was found, `1` when no plan exists within the bound, `2` on
an input error and `3` on a timeout.

### Python API

```python
from pysmtplan import Planner, PlannerOptions

planner = Planner.from_files("domain.pddl", "problem.pddl", PlannerOptions(upper_bound=10))
result = planner.solve()
if result.plan:
    print(result.plan.to_pddl())
    for step in result.plan.steps:
        print(step.time, step.name, step.parameters, step.duration)
```

`Planner` also accepts a `unified_planning.model.Problem` directly, so problems can be built
programmatically. `planner.to_smt2(H)` returns the SMT-LIB 2 encoding for `H` happenings.

## How it works

1. **Parsing** (`pysmtplan.pddl`): the files are read with unified-planning's `PDDLReader`.
   Its grammar is stricter than VAL's, so a small, purely syntactic normalisation pass runs
   first: CRLF line endings and comments are removed, `? g` becomes `?g`, a single-bound
   `(<= ?duration e)` becomes `(and (>= ?duration 0) (<= ?duration e))`, and top-level domain
   structures are reordered so that actions precede `:process` and `:event` blocks. Disable it
   with `--no-normalize` / `PlannerOptions(normalize_pddl=False)`.
2. **Grounding** (`pysmtplan.grounding`): unified-planning's own grounder refuses processes and
   events, so operators are instantiated with its expression substituter. Fluents that nothing
   ever modifies are folded into constants and operators whose conditions become `false` are
   dropped, like VAL's `filterOps` in the original.
3. **Algebra** (`pysmtplan.algebra`): for every numeric fluent with continuous effects and every
   combination of operators that may be running during an interval, the derivative is
   integrated symbolically with sympy, after substituting the flows of the fluents it depends
   on (so `dd/dt = v`, `dv/dt = a` yields `d0 + v0·t + a·t²/2`). Cyclic dependencies such as
   `dx/dt = x` are not polynomial in time and are rejected, as in the original.
4. **Encoding** (`pysmtplan.encoder`): the happening-based encoding of the paper. Each
   happening `h` has a time `t[h]`, a gap `d[h]`, and `B` state layers (the cascade bound):
   events fire at layers `0..B-2`, actions read layer `B-2` and write layer `B-1`, and the
   flows link layer `B-1` of one happening to layer 0 of the next. Explanatory frame axioms,
   the start/run/end bookkeeping of durative actions and processes, the boundary ("must")
   constraints that force a happening where an event or process condition changes sign, and
   timed initial literals follow the C++ encoder. The encoding is incremental: deepening adds
   happenings to the same solver and the goal is passed as an assumption.
5. **Search** (`pysmtplan.planner`): iterative deepening over the number of happenings, then
   plan extraction from the z3 model.

## Differences from the original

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

* Conditional and universally quantified effects, timed goals and trajectory constraints are
  rejected with `UnsupportedFeatureError`. Disjunctive and quantified conditions are fine.
* `?duration` may appear in duration constraints but not inside effect expressions, and a
  duration constraint must be `=` or a two-sided interval (a lone `<=` bound is rewritten by
  the normaliser; a lone `>=` bound is not). Both are restrictions of the unified-planning
  reader.
* Continuous change must be polynomial in time.
* Numeric fluents without an initial value are left unconstrained, with a warning (the
  original behaves the same way; the `generator_events` benchmark relies on it).
* The encoding inherits the semantics of the original: an event enabled by the effects of an
  action fires at the next happening, not instantaneously.

## Benchmarks

`benchmarks/` contains the PDDL+ benchmark domains distributed with SMTPlan+ (see
[`benchmarks/README.md`](benchmarks/README.md)). On a laptop the `car_nodrag`,
`generator_linear` and `generator_events` instances with a few tanks solve in well under a
second each; the number of flows grows exponentially with the number of operators that change
one fluent, so the larger generator instances take longer, as with the original.

## Development

```bash
pip install -e ".[dev]"
pytest             # unit tests, benchmark plans validated by small simulators, CLI tests
ruff check . && ruff format --check .
```
