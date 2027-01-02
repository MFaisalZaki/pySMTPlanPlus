"""The happening-based SMT encoding of SMTPlan+ (Cashmore et al., ICAPS 2016).

A plan with ``H`` happenings is encoded over happenings ``h = 0 .. H-1``.
Each happening has a time ``t[h]`` and a gap ``d[h]`` to the next one.  The
state at a happening is a chain of ``B`` layers (``B`` is the cascade bound):
layer 0 is the state on arrival (after continuous change and timed initial
literals), events fire at layers ``0 .. B-2`` and write the next layer, and
actions read layer ``B-2`` and write layer ``B-1``.  Between happenings the
numeric fluents follow the polynomial flows computed by the
:class:`~pysmtplan.algebra.Algebraist`.

The encoding is incremental: :meth:`HappeningEncoder.encode` extends the
solver to ``H`` happenings and the goal is passed to the solver as an
assumption so that the same solver can be reused for the next horizon.

Deviations from the original C++ encoder are deliberate and documented in
the README: mutual exclusion covers every read/write conflict between two
operators at one happening (the original only guards at-start conditions
against at-start delete effects), over-all literal conditions are also
checked when the action ends (the original does this only for numeric
conditions) and event effects at cascade layer ``b`` write layer ``b+1``
for every cascade bound (the original hard-codes the last two layers).
"""

from __future__ import annotations

import itertools
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from fractions import Fraction
from typing import TYPE_CHECKING

import z3
from unified_planning.model import EffectKind, FNode
from unified_planning.model.operators import OperatorKind
from unified_planning.model.walkers.generic import handles

from .errors import UnsupportedFeatureError
from .expressions import ArithmeticConverter
from .grounding import (
    GroundAction,
    GroundDurativeAction,
    GroundEffect,
    GroundEvent,
    GroundProblem,
    GroundProcess,
)
from .options import PlannerOptions

if TYPE_CHECKING:  # it loads sympy, which takes a while
    from .algebra import Algebraist

# z3.And([]) and z3.Or([]) build applications without arguments, which z3
# prints as the invalid SMT-LIB terms "and" and "or"; these two keep the
# exported encoding well formed. They also take their arguments as they are:
# z3.And and z3.Or look up and compare the sort of each one, which takes longer
# than all the rest of a large encoding.


def _nary(make, args: list[z3.BoolRef]) -> z3.BoolRef:
    ctx = args[0].ctx
    asts = (z3.Ast * len(args))(*[arg.as_ast() for arg in args])
    return z3.BoolRef(make(ctx.ref(), len(args), asts), ctx)


def z3_or(args: list[z3.BoolRef]) -> z3.BoolRef:
    if not args:
        return z3.BoolVal(False)
    if len(args) == 1:
        return args[0]
    return _nary(z3.Z3_mk_or, args)


def z3_and(args: list[z3.BoolRef]) -> z3.BoolRef:
    if not args:
        return z3.BoolVal(True)
    if len(args) == 1:
        return args[0]
    return _nary(z3.Z3_mk_and, args)


def collect_comparisons(expr: FNode) -> list[tuple[FNode, FNode]]:
    """All numeric comparisons ``(lhs, rhs)`` occurring in a condition."""
    if (expr.is_le() or expr.is_lt() or expr.is_equals()) and not expr.args[0].type.is_bool_type():
        if expr.args[0].type.is_user_type():
            return []
        return [(expr.args[0], expr.args[1])]
    out: list[tuple[FNode, FNode]] = []
    for arg in expr.args:
        out.extend(collect_comparisons(arg))
    return out


def literal_polarities(expr: FNode, positive: bool = True) -> set[tuple[FNode, bool]]:
    """Ground boolean fluents in a condition, with the polarity they occur in."""
    if expr.is_fluent_exp():
        return {(expr, positive)} if expr.fluent().type.is_bool_type() else set()
    if expr.is_not():
        return literal_polarities(expr.args[0], not positive)
    if expr.is_implies():
        return literal_polarities(expr.args[0], not positive) | literal_polarities(
            expr.args[1], positive
        )
    if expr.is_iff():
        out: set[tuple[FNode, bool]] = set()
        for arg in expr.args:
            out |= literal_polarities(arg, True) | literal_polarities(arg, False)
        return out
    out = set()
    for arg in expr.args:
        out |= literal_polarities(arg, positive)
    return out


def numeric_fluents(expr: FNode) -> set[FNode]:
    """Ground numeric fluents read by an expression."""
    fluents = expr.environment.free_vars_extractor.get(expr)
    return {f for f in fluents if not f.type.is_bool_type()}


class _Z3Converter(ArithmeticConverter):
    """Ground conditions and values as z3 terms over the state at happening ``h``, layer ``b``."""

    def __init__(self, encoder: HappeningEncoder):
        super().__init__()
        self._enc = encoder

    def fluent(self, expression: FNode, h: int, b: int) -> z3.ExprRef:
        g = self._enc.g
        if expression.type.is_bool_type():
            return self._enc.lit[g.literal_index[expression]][h][b]
        return self._enc.fn[g.function_index[expression]][h][b]

    def number(self, value: Fraction) -> z3.ArithRef:
        return z3.RealVal(value)

    def walk_bool_constant(self, expression: FNode, args: list, **kwargs) -> z3.BoolRef:
        return z3.BoolVal(expression.is_true())

    def walk_and(self, expression: FNode, args: list, **kwargs) -> z3.BoolRef:
        return z3_and(args)

    def walk_or(self, expression: FNode, args: list, **kwargs) -> z3.BoolRef:
        return z3_or(args)

    def walk_not(self, expression: FNode, args: list, **kwargs) -> z3.BoolRef:
        return z3.Not(args[0])

    def walk_implies(self, expression: FNode, args: list, **kwargs) -> z3.BoolRef:
        return z3.Implies(args[0], args[1])

    def walk_le(self, expression: FNode, args: list, **kwargs) -> z3.BoolRef:
        return args[0] <= args[1]

    def walk_lt(self, expression: FNode, args: list, **kwargs) -> z3.BoolRef:
        return args[0] < args[1]

    @handles(OperatorKind.IFF, OperatorKind.EQUALS)
    def walk_equal(self, expression: FNode, args: list, **kwargs) -> z3.BoolRef:
        return args[0] == args[1]


@dataclass
class _Reader:
    """An operator part that reads the state at a happening."""

    op_id: int
    variable: z3.BoolRef
    literals: set[tuple[int, bool]] = field(default_factory=set)
    functions: set[int] = field(default_factory=set)


@dataclass
class _Writer:
    """An operator part that writes the state at a happening."""

    op_id: int
    variable: z3.BoolRef
    adds: set[int] = field(default_factory=set)
    deletes: set[int] = field(default_factory=set)
    functions: set[int] = field(default_factory=set)
    reads: set[int] = field(default_factory=set)


class HappeningEncoder:
    """Incrementally encodes a ground PDDL+ problem into a z3 solver.

    All happenings but the first have the same constraints, over the variables
    of the happening and of the one before. So they are built for one, and the
    others get them with their own variables put in, by z3 (:meth:`_repeat`). In
    a problem without time, and without a memory of the past, already the first
    happening is like the others.

    Two layers share the variable of a fluent if nothing can change it between
    them, so there is no constraint to say that it stays as it is.

    :param algebra: The flows of the problem; None if nothing changes continuously.
    """

    def __init__(self, ground: GroundProblem, algebra: Algebraist | None, options: PlannerOptions):
        self.g = ground
        self.opt = options
        self.H = 0
        self.timeout = options.solver_timeout  # seconds, of each call to the solver
        self.solver = self._make_solver()
        self.assertions = 0
        self._goal: z3.BoolRef | None = None
        self._goal_horizon = 0
        self._answered_by: z3.Solver = self.solver
        self.alg = algebra
        self.B = options.cascade_bound

        self.t: list[z3.ArithRef] = []
        self.d: list[z3.ArithRef] = []
        self.lit: list[list[list[z3.BoolRef]]] = [[] for _ in ground.literals]
        self.fn: list[list[list[z3.ArithRef]]] = [[] for _ in ground.functions]
        self.sta: dict[int, list[z3.BoolRef]] = {}
        self.end: dict[int, list[z3.BoolRef]] = {}
        self.run: dict[int, list[z3.BoolRef]] = {}
        self.dur: dict[int, list[z3.ArithRef]] = {}
        self.ev: dict[int, list[list[z3.BoolRef]]] = {}
        self.til: dict[int, list[z3.BoolRef]] = {}
        # trajectory constraints: the memory of each one after the last encoded
        # state, and what each happening would owe if it were the last
        self._memory: list[tuple[z3.BoolRef, ...]] = [() for _ in ground.constraints]
        self._owed: list[list[z3.BoolRef]] = []
        self._remembered: list[list[tuple[str, z3.BoolRef]]] = []
        # the happening that the later ones repeat, and its constraints
        self._pattern = 0 if ground.timeless and not ground.constraints else 1
        self._record: list[z3.BoolRef] | None = None
        self._repeated: z3.BoolRef | None = None
        self._converter = _Z3Converter(self)
        self._build_tables()

    # -- setup -----------------------------------------------------------

    def _make_solver(self) -> z3.Solver:
        if self.opt.solver == "qfnra-nlsat":
            solver = z3.Tactic("qfnra-nlsat").solver()
        else:
            solver = z3.Solver()
        if self.opt.random_seed is not None:
            z3.set_param("smt.random_seed", self.opt.random_seed)
            z3.set_param("nlsat.seed", self.opt.random_seed)
        return solver

    def _build_tables(self) -> None:
        """Index which operators add, delete or assign each fluent, and on what condition."""
        n_lit, n_fn = len(self.g.literals), len(self.g.functions)
        self.lit_start_add = [[] for _ in range(n_lit)]
        self.lit_start_del = [[] for _ in range(n_lit)]
        self.lit_end_add = [[] for _ in range(n_lit)]
        self.lit_end_del = [[] for _ in range(n_lit)]
        self.lit_event_add = [[] for _ in range(n_lit)]
        self.lit_event_del = [[] for _ in range(n_lit)]
        self.lit_til_add = [[] for _ in range(n_lit)]
        self.lit_til_del = [[] for _ in range(n_lit)]
        self.fn_start_assign = [[] for _ in range(n_fn)]
        self.fn_end_assign = [[] for _ in range(n_fn)]
        self.fn_event_assign = [[] for _ in range(n_fn)]
        self.fn_til_assign = [[] for _ in range(n_fn)]

        def register(effects: Iterable[GroundEffect], op_id: int, add, delete, assign) -> None:
            for e in effects:
                if e.is_boolean:
                    idx = self.g.literal_index[e.fluent]
                    (add if e.is_add else delete)[idx].append((op_id, e.condition))
                elif not e.is_continuous:
                    assign[self.g.function_index[e.fluent]].append((op_id, e.condition))

        for a in self.g.actions:
            register(a.effects, a.id, self.lit_start_add, self.lit_start_del, self.fn_start_assign)
        for d in self.g.durative_actions:
            register(
                d.start_effects, d.id, self.lit_start_add, self.lit_start_del, self.fn_start_assign
            )
            register(d.end_effects, d.id, self.lit_end_add, self.lit_end_del, self.fn_end_assign)
        for ev in self.g.events:
            register(
                ev.effects, ev.id, self.lit_event_add, self.lit_event_del, self.fn_event_assign
            )
        for til in self.g.tils:
            register(til.effects, til.id, self.lit_til_add, self.lit_til_del, self.fn_til_assign)

        def changes(arriving: bool, event: bool, action: bool) -> list[bool]:
            """Whether the fluent may be another at each layer than at the one before."""
            return [arriving] + [event] * (self.B - 2) + [event or action]

        self._lit_changes = [
            changes(
                bool(self.lit_til_add[i] or self.lit_til_del[i]),
                bool(self.lit_event_add[i] or self.lit_event_del[i]),
                bool(
                    self.lit_start_add[i]
                    or self.lit_start_del[i]
                    or self.lit_end_add[i]
                    or self.lit_end_del[i]
                ),
            )
            for i in range(n_lit)
        ]
        self._fn_changes = [
            changes(
                bool(self.fn_til_assign[i]) or self._has_flows(i),
                bool(self.fn_event_assign[i]),
                bool(self.fn_start_assign[i] or self.fn_end_assign[i]),
            )
            for i in range(n_fn)
        ]

    def _has_flows(self, fid: int) -> bool:
        return self.alg is not None and self.alg.has_flows(fid)

    # -- expressions -----------------------------------------------------

    def expr(self, e: FNode, h: int, b: int) -> z3.ExprRef:
        """Translate a ground expression evaluated at happening ``h``, layer ``b``."""
        return self._converter.convert(e, h=h, b=b)

    def conditions(self, conds: Iterable[FNode], h: int, b: int) -> z3.BoolRef:
        return z3_and([self.expr(c, h, b) for c in conds])

    def duration(self, model: z3.ModelRef, op_id: int, h: int) -> Fraction | None:
        """How long the operator that starts at happening ``h`` takes; None for an
        instantaneous action."""
        return model_value(model, self.dur[op_id][h]) if op_id in self.dur else None

    def value(self, fluent: FNode, happenings: int) -> z3.ExprRef:
        """The value of a ground fluent after that many happenings, 0 for the initial state."""
        if fluent in self.g.literal_index or fluent in self.g.function_index:
            return self._value(fluent, happenings)
        initial = self.g.problem.initial_value(fluent)  # nothing ever changes it
        if fluent.type.is_bool_type():
            return z3.BoolVal(initial.is_true())
        return z3.RealVal(Fraction(initial.constant_value()))

    def _value(self, fluent: FNode, happenings: int) -> z3.ExprRef:
        if fluent in self.g.literal_index:
            layers = self.lit[self.g.literal_index[fluent]]
        else:
            layers = self.fn[self.g.function_index[fluent]]
        return layers[happenings - 1][self.B - 1] if happenings else layers[0][0]

    def _fires(self, trigger: z3.BoolRef, condition: FNode, h: int, b: int) -> z3.BoolRef:
        """``trigger`` occurs with ``condition`` true at layer ``b``: the effect takes place."""
        return trigger if condition.is_true() else z3.And(trigger, self.expr(condition, h, b))

    def _term(self, coeff, monomial, h: int) -> z3.ArithRef:
        factors: list[z3.ArithRef] = [z3.RealVal(coeff)]
        for symbol, exponent in monomial.items():
            if symbol is self.alg.t:
                base = self.d[h]
            else:
                base = self.fn[self.alg.fluent_id(symbol)][h][self.B - 1]
            factors.extend([base] * exponent)
        return z3.Product(factors) if len(factors) > 1 else factors[0]

    @staticmethod
    def _sum(terms: list[z3.ArithRef]) -> z3.ArithRef:
        if not terms:
            return z3.RealVal(0)
        return z3.Sum(terms) if len(terms) > 1 else terms[0]

    def _terms(self, polynomial):
        from .algebra import polynomial_terms

        return polynomial_terms(polynomial)

    def flow_expr(self, polynomial, h: int) -> z3.ArithRef:
        """A flow polynomial over the interval starting at happening ``h``."""
        return self._sum([self._term(c, m, h) for c, m in self._terms(polynomial)])

    def guarded_flow_expr(self, polynomial, h: int) -> z3.ArithRef:
        """A guarded flow: terms with operator indicators become ``If(running, term, 0)``."""
        groups: dict[frozenset[int], list[z3.ArithRef]] = defaultdict(list)
        for coeff, monomial in self._terms(polynomial):
            operators = frozenset(
                self.alg.operator_id(s) for s in monomial if self.alg.is_indicator(s)
            )
            rest = {s: e for s, e in monomial.items() if not self.alg.is_indicator(s)}
            groups[operators].append(self._term(coeff, rest, h))
        terms = []
        for operators, parts in sorted(groups.items(), key=lambda kv: sorted(kv[0])):
            value = self._sum(parts)
            if operators:
                guard = z3_and([self.run[op][h] for op in sorted(operators)])
                value = z3.If(guard, value, z3.RealVal(0))
            terms.append(value)
        return self._sum(terms)

    # -- encoding ---------------------------------------------------------

    def encode(self, H: int) -> None:
        """Extend the encoding to ``H`` happenings."""
        for h in range(self.H, H):
            self._declare(h)
            if h == 0:
                self._encode_initial_state()
            if h > self._pattern:
                self._repeat(h)
                continue
            self._record = []
            self._encode_happening(h)
            constraints, self._record = self._record, None
            self.solver.add(constraints)
            if h == self._pattern:
                self._repeated = z3_and(constraints)
        self.H = max(self.H, H)

    def add(self, constraint: z3.BoolRef) -> None:
        if self._record is None:
            self.solver.add(constraint)
        else:
            self._record.append(constraint)
        self.assertions += 1

    def _encode_happening(self, h: int) -> None:
        self._encode_timing(h)
        self._encode_tils(h)
        for a in self.g.actions:
            self._encode_action(a, h)
        for d in self.g.durative_actions:
            self._encode_durative(d, h)
        for p in self.g.processes:
            self._encode_process(p, h)
        for ev in self.g.events:
            self._encode_event(ev, h)
        self._encode_literal_support(h)
        self._encode_function_support(h)
        self._encode_function_flows(h)
        if self.opt.sequential:
            self._encode_single_start(h)
        if not self.opt.sequential or self.g.durative_actions:
            self._encode_mutexes(h)
        self._encode_trajectory_constraints(h)

    def _variables(self, h: int) -> Iterator[z3.ExprRef]:
        """The variables of happening ``h``, in the same order for every one."""
        for layers in itertools.chain(self.lit, self.fn):
            yield from layers[h]
        for table in (self.sta, self.end, self.run, self.dur, self.til):
            for variables in table.values():
                yield variables[h]
        for triggers in self.ev.values():
            yield from triggers[h]
        if not self.g.timeless:
            yield self.t[h]
            yield self.d[h]

    def _repeat(self, h: int) -> None:
        """Give happening ``h`` the constraints of the pattern."""
        k = self._pattern
        # what the constraint carries from the past has new variables here as well
        if self._remembered:
            again = [(stem, z3.Bool(f"{stem}@{h}")) for stem, _ in self._remembered[k]]
            self._remembered.append(again)
        new: dict[int, tuple[z3.ExprRef, z3.ExprRef]] = {}
        for back in range(min(k, 1) + 1):
            olds, news = self._variables(k - back), self._variables(h - back)
            if self._remembered:
                olds = itertools.chain(olds, (v for _, v in self._remembered[k - back]))
                news = itertools.chain(news, (v for _, v in self._remembered[h - back]))
            for old, replacement in zip(olds, news, strict=True):
                new[old.get_id()] = (old, replacement)
        pairs = [pair for pair in new.values() if pair[0].get_id() != pair[1].get_id()]
        assert self._repeated is not None
        self.solver.add(z3.substitute(self._repeated, *pairs))
        self.assertions += 1
        self._owed.append([z3.substitute(owed, *pairs) for owed in self._owed[k]])

    def _declare(self, h: int) -> None:
        if self.g.timeless:  # as soon as can be
            self.t.append(z3.RealVal(h * self.opt.min_happening_gap))
            self.d.append(z3.RealVal(self.opt.min_happening_gap))
        else:
            self.t.append(z3.Real(f"t{h}"))
            self.d.append(z3.Real(f"d{h}"))

        def layers(sort, fluent, before, changes: list[bool]) -> None:
            state = [] if h else [sort(f"{fluent}@0.0")]
            last = before[h - 1][-1] if h else None
            for b in range(len(state), self.B):
                last = state[-1] if state else last
                state.append(sort(f"{fluent}@{h}.{b}") if changes[b] else last)
            before.append(state)

        for i, lit in enumerate(self.g.literals):
            layers(z3.Bool, lit, self.lit[i], self._lit_changes[i])
        for i, fn in enumerate(self.g.functions):
            layers(z3.Real, fn, self.fn[i], self._fn_changes[i])
        for op in itertools.chain(self.g.durative_actions, self.g.processes):
            self.sta.setdefault(op.id, []).append(z3.Bool(f"{op.label}@{h}.sta"))
            self.end.setdefault(op.id, []).append(z3.Bool(f"{op.label}@{h}.end"))
            self.run.setdefault(op.id, []).append(z3.Bool(f"{op.label}@{h}.run"))
            self.dur.setdefault(op.id, []).append(z3.Real(f"{op.label}@{h}.dur"))
        for a in self.g.actions:
            self.sta.setdefault(a.id, []).append(z3.Bool(f"{a.label}@{h}.sta"))
        for ev in self.g.events:
            self.ev.setdefault(ev.id, []).append(
                [z3.Bool(f"{ev.label}@{h}.{b}") for b in range(self.B - 1)]
            )
        for til in self.g.tils:
            self.til.setdefault(til.id, []).append(z3.Bool(f"til{til.id}@{h}"))

    def _encode_timing(self, h: int) -> None:
        if self.g.timeless:
            return
        if h == 0:
            self.add(self.t[0] == 0)
        else:
            self.add(self.t[h] == self.t[h - 1] + self.d[h - 1])
            self.add(self.t[h] > self.t[h - 1])
        self.add(self.d[h] >= z3.RealVal(self.opt.min_happening_gap))

    def _encode_initial_state(self) -> None:
        for i, lit in enumerate(self.g.literals):
            var = self.lit[i][0][0]
            self.add(var if lit in self.g.initial_true else z3.Not(var))
        for i, fn in enumerate(self.g.functions):
            if fn in self.g.initial_values:
                self.add(self.fn[i][0][0] == z3.RealVal(self.g.initial_values[fn]))

    def _encode_tils(self, h: int) -> None:
        for til in self.g.tils:
            var = self.til[til.id][h]
            time = z3.RealVal(til.time)
            self.add(var == (self.t[h] == time))
            if h > 0:
                # a happening must coincide with the TIL if the plan spans it
                self.add((self.t[h] - time) * (self.t[h - 1] - time) >= 0)
            for e in til.effects:
                if e.is_boolean:
                    target = self.lit[self.g.literal_index[e.fluent]][h][0]
                    self.add(z3.Implies(var, target if e.is_add else z3.Not(target)))
                else:
                    target = self.fn[self.g.function_index[e.fluent]][h][0]
                    self.add(z3.Implies(var, target == self.expr(e.value, h, 0)))

    # -- discrete effects -------------------------------------------------

    def _apply_effects(
        self, trigger: z3.BoolRef, effects: Iterable[GroundEffect], h: int, read: int, write: int
    ) -> None:
        """``trigger`` at happening ``h`` applies ``effects`` from layer ``read`` to ``write``.

        The increases and decreases of one fluent add up; one may not take
        place together with an assignment to it.
        """
        totals: dict[int, z3.ArithRef] = {}
        assigned: dict[int, list[z3.BoolRef]] = defaultdict(list)
        changed: dict[int, list[z3.BoolRef]] = defaultdict(list)
        for e in effects:
            if e.is_continuous:
                continue
            fires = self._fires(trigger, e.condition, h, read)
            if e.is_boolean:
                target = self.lit[self.g.literal_index[e.fluent]][h][write]
                self.add(z3.Implies(fires, target if e.is_add else z3.Not(target)))
                continue
            fid = self.g.function_index[e.fluent]
            value = self.expr(e.value, h, read)
            if e.kind == EffectKind.ASSIGN:
                self.add(z3.Implies(fires, self.fn[fid][h][write] == value))
                assigned[fid].append(fires)
                continue
            if not e.condition.is_true():
                value = z3.If(fires, value, z3.RealVal(0))
            total = totals.get(fid, self.fn[fid][h][read])
            if e.kind == EffectKind.INCREASE:
                totals[fid] = total + value
            elif e.kind == EffectKind.DECREASE:
                totals[fid] = total - value
            else:
                raise UnsupportedFeatureError(f"unsupported effect kind {e.kind}")
            changed[fid].append(fires)
        for fid, total in totals.items():
            self.add(z3.Implies(z3_or(changed[fid]), self.fn[fid][h][write] == total))
            if fid in assigned:
                self.add(z3.Not(z3.And(z3_or(assigned[fid]), z3_or(changed[fid]))))

    # -- operators --------------------------------------------------------

    def _encode_action(self, a: GroundAction, h: int) -> None:
        sta = self.sta[a.id][h]
        self.add(z3.Implies(sta, self.conditions(a.preconditions, h, self.B - 2)))
        self._apply_effects(sta, a.effects, h, self.B - 2, self.B - 1)

    def _encode_running_operator(self, op_id: int, h: int) -> None:
        """Constraints H9-H10 / P7-P8: start, run, end and remaining duration."""
        sta, end, run, dur = (
            self.sta[op_id][h],
            self.end[op_id][h],
            self.run[op_id][h],
            self.dur[op_id][h],
        )
        self.add(run == (dur > 0))
        self.add(z3.Not(run) == (dur == 0))
        self.add(z3.Implies(sta, run))
        self.add(z3.Implies(end, dur == 0))
        if h > 0:
            prev_run, prev_dur = self.run[op_id][h - 1], self.dur[op_id][h - 1]
            self.add(z3.Implies(prev_run, dur == prev_dur - self.d[h - 1]))
            self.add(z3.Implies(end, prev_run))
            self.add(z3.Implies(sta, z3.Not(prev_run)))
            self.add(z3.Implies(run, z3.Or(prev_run, sta)))
            self.add(z3.Implies(z3.Not(run), z3.Or(z3.Not(prev_run), end)))
        else:
            self.add(z3.Not(end))
            self.add(run == sta)

    def _encode_durative(self, d: GroundDurativeAction, h: int) -> None:
        self._encode_running_operator(d.id, h)
        sta, end, run, dur = (
            self.sta[d.id][h],
            self.end[d.id][h],
            self.run[d.id][h],
            self.dur[d.id][h],
        )
        b = self.B - 2
        lower = self.expr(d.duration_lower, h, b)
        upper = self.expr(d.duration_upper, h, b)
        self.add(z3.Implies(sta, dur > lower if d.lower_open else dur >= lower))
        self.add(z3.Implies(sta, dur < upper if d.upper_open else dur <= upper))
        self.add(z3.Implies(sta, self.conditions(d.start_conditions, h, b)))
        self.add(z3.Implies(end, self.conditions(d.end_conditions, h, b)))
        overall = self.conditions(d.overall_conditions, h, b)
        self.add(z3.Implies(run, overall))
        self.add(z3.Implies(end, overall))
        self._apply_effects(sta, d.start_effects, h, b, self.B - 1)
        self._apply_effects(end, d.end_effects, h, b, self.B - 1)

    def _boundary_constraints(self, conds: list[FNode], h: int) -> list[z3.BoolRef]:
        """The 'must' constraints: no comparison changes sign between h-1 and h."""
        out = []
        for cond in conds:
            for lhs, rhs in collect_comparisons(cond):
                before = self.expr(lhs, h - 1, self.B - 1) - self.expr(rhs, h - 1, self.B - 1)
                after = self.expr(lhs, h, 0) - self.expr(rhs, h, 0)
                out.append(before * after >= 0)
        return out

    def _encode_process(self, p: GroundProcess, h: int) -> None:
        self._encode_running_operator(p.id, h)
        self.add(self.run[p.id][h] == self.conditions(p.preconditions, h, self.B - 1))
        if h > 0:
            for must in self._boundary_constraints(p.preconditions, h):
                self.add(z3.Implies(self.run[p.id][h - 1], must))

    def _encode_event(self, ev: GroundEvent, h: int) -> None:
        for b in range(self.B - 1):
            trigger = self.ev[ev.id][h][b]
            self.add(trigger == self.conditions(ev.preconditions, h, b))
            self._apply_effects(trigger, ev.effects, h, b, b + 1)
        if h > 0:
            for must in self._boundary_constraints(ev.preconditions, h):
                self.add(must)

    # -- frame axioms -----------------------------------------------------

    def _firing_events(self, table: list[tuple[int, FNode]], h: int, b: int) -> list[z3.BoolRef]:
        """What of an effect table of the events takes place at layer ``b``."""
        return [self._fires(self.ev[e][h][b], c, h, b) for e, c in table]

    def _firing(
        self, starts: list[tuple[int, FNode]], ends: list[tuple[int, FNode]], h: int
    ) -> list[z3.BoolRef]:
        """What of the start and end effect tables of the actions takes place."""
        b = self.B - 2
        return [self._fires(self.sta[op][h], c, h, b) for op, c in starts] + [
            self._fires(self.end[op][h], c, h, b) for op, c in ends
        ]

    def _encode_literal_support(self, h: int) -> None:
        """Constraints H1-H4 / P5-P6: explanatory frame axioms for literals."""
        for i in range(len(self.g.literals)):
            vars_h = self.lit[i][h]
            for b in range(1, self.B):
                if not self._lit_changes[i][b]:
                    continue
                adders = [vars_h[b - 1]] + self._firing_events(self.lit_event_add[i], h, b - 1)
                deleters = [z3.Not(vars_h[b - 1])]
                deleters += self._firing_events(self.lit_event_del[i], h, b - 1)
                if b == self.B - 1:
                    adders += self._firing(self.lit_start_add[i], self.lit_end_add[i], h)
                    deleters += self._firing(self.lit_start_del[i], self.lit_end_del[i], h)
                self.add(z3.Implies(vars_h[b], z3_or(adders)))
                self.add(z3.Implies(z3.Not(vars_h[b]), z3_or(deleters)))
            if h > 0 and self._lit_changes[i][0]:
                previous = self.lit[i][h - 1][self.B - 1]
                adders = [previous] + [self.til[t][h] for t, _ in self.lit_til_add[i]]
                deleters = [z3.Not(previous)] + [self.til[t][h] for t, _ in self.lit_til_del[i]]
                self.add(z3.Implies(vars_h[0], z3_or(adders)))
                self.add(z3.Implies(z3.Not(vars_h[0]), z3_or(deleters)))

    def _encode_function_support(self, h: int) -> None:
        """Constraints H5-H6: a numeric fluent only changes when something assigns it."""
        for i in range(len(self.g.functions)):
            vars_h = self.fn[i][h]
            for b in range(1, self.B):
                if not self._fn_changes[i][b]:
                    continue
                changers = self._firing_events(self.fn_event_assign[i], h, b - 1)
                if b == self.B - 1:
                    changers += self._firing(self.fn_start_assign[i], self.fn_end_assign[i], h)
                self.add(z3_or(changers + [vars_h[b - 1] == vars_h[b]]))

    def _encode_function_flows(self, h: int) -> None:
        """Continuous change between happenings ``h-1`` and ``h``."""
        if h == 0:
            return
        for i in range(len(self.g.functions)):
            if not self._fn_changes[i][0]:
                continue
            arrive = self.fn[i][h][0]
            leave = self.fn[i][h - 1][self.B - 1]
            til_vars = [self.til[t][h] for t, _ in self.fn_til_assign[i]]
            if not self._has_flows(i):
                self.add(z3_or([arrive == leave] + til_vars))
                continue
            no_til = z3_and([z3.Not(v) for v in til_vars])
            if self.opt.flow_encoding == "sum":
                value = self.guarded_flow_expr(self.alg.sum_flows[i], h - 1)
                self.add(z3.Implies(no_til, arrive == value))
                continue
            idle = z3_and([z3.Not(self.run[op][h - 1]) for op in self.alg.contributors(i)])
            self.add(z3.Implies(z3.And(idle, no_til), arrive == leave))
            for flow in self.alg.flows[i]:
                active = z3_and(
                    [
                        self.run[op][h - 1] if running else z3.Not(self.run[op][h - 1])
                        for op, running in sorted(flow.condition.items())
                    ]
                )
                self.add(
                    z3.Implies(
                        z3.And(active, no_til), arrive == self.flow_expr(flow.polynomial, h - 1)
                    )
                )

    # -- mutual exclusion -------------------------------------------------

    def _readers_and_writers(self, h: int) -> tuple[list[_Reader], list[_Writer]]:
        readers: list[_Reader] = []
        writers: list[_Writer] = []
        lit_idx, fn_idx = self.g.literal_index, self.g.function_index

        def reader(op_id: int, var: z3.BoolRef, conds: Iterable[FNode]) -> None:
            r = _Reader(op_id, var)
            for c in conds:
                r.literals |= {(lit_idx[f], pol) for f, pol in literal_polarities(c)}
                r.functions |= {fn_idx[f] for f in numeric_fluents(c)}
            if r.literals or r.functions:
                readers.append(r)

        def writer(op_id: int, var: z3.BoolRef, effects: Iterable[GroundEffect]) -> None:
            by_condition: dict[FNode, _Writer] = {}
            for e in effects:
                if e.is_continuous:
                    continue
                if e.condition not in by_condition:
                    fires = self._fires(var, e.condition, h, self.B - 2)
                    by_condition[e.condition] = _Writer(op_id, fires)
                    if not e.condition.is_true():
                        # whether it takes place or not, the condition was read
                        unless = e.condition.environment.expression_manager.Not(e.condition)
                        reader(op_id, fires, [e.condition])
                        reader(op_id, self._fires(var, unless, h, self.B - 2), [unless])
                w = by_condition[e.condition]
                if e.is_boolean:
                    (w.adds if e.is_add else w.deletes).add(lit_idx[e.fluent])
                else:
                    w.functions.add(fn_idx[e.fluent])
                    w.reads |= {fn_idx[f] for f in numeric_fluents(e.value)}
            writers.extend(by_condition.values())

        for a in self.g.actions:
            reader(a.id, self.sta[a.id][h], a.preconditions)
            writer(a.id, self.sta[a.id][h], a.effects)
        for d in self.g.durative_actions:
            reader(
                d.id, self.sta[d.id][h], d.start_conditions + [d.duration_lower, d.duration_upper]
            )
            reader(d.id, self.end[d.id][h], d.end_conditions + d.overall_conditions)
            reader(d.id, self.run[d.id][h], d.overall_conditions)
            writer(d.id, self.sta[d.id][h], d.start_effects)
            writer(d.id, self.end[d.id][h], d.end_effects)
        return readers, writers

    def _encode_single_start(self, h: int) -> None:
        """At most one action starts at the happening."""
        starts = [self.sta[op.id][h] for op in self.g.plan_operators]
        if len(starts) > 1:
            self.add(z3.AtMost(*starts, 1))

    def _encode_mutexes(self, h: int) -> None:
        """Two actions may not read and write the same fluent at one happening."""
        readers, writers = self._readers_and_writers(h)
        seen: set[tuple[int, int]] = set()

        def exclude(x: z3.BoolRef, y: z3.BoolRef) -> None:
            key = (x.get_id(), y.get_id())
            if key in seen or (key[1], key[0]) in seen:
                return
            seen.add(key)
            self.add(z3.Or(z3.Not(x), z3.Not(y)))

        for r in readers:
            for w in writers:
                if r.op_id == w.op_id:
                    continue
                conflict = (r.functions & w.functions) or any(
                    (pol and lit in w.deletes) or (not pol and lit in w.adds)
                    for lit, pol in r.literals
                )
                if conflict:
                    exclude(r.variable, w.variable)
        for w1, w2 in itertools.combinations(writers, 2):
            if w1.op_id == w2.op_id:
                continue
            if (
                (w1.functions & w2.functions)
                or (w1.reads & w2.functions)
                or (w2.reads & w1.functions)
            ):
                exclude(w1.variable, w2.variable)

    # -- trajectory constraints -------------------------------------------

    def _remember(self, stem: str, value: z3.BoolRef) -> z3.BoolRef:
        """A fresh variable equal to ``value``, to carry a fact along the state sequence."""
        var = z3.Bool(f"{stem}@{len(self._remembered) - 1}")
        self._remembered[-1].append((stem, var))
        self.add(var == value)
        return var

    def _encode_trajectory_constraints(self, h: int) -> None:
        """PDDL3 trajectory constraints over the state sequence of the plan.

        The sequence is every cascade layer of every happening, in order.
        Each constraint keeps a memory of the states so far in auxiliary
        variables, so the encoding is linear in the number of states and
        stays valid when happenings are added; what must hold by the end of
        the plan (``sometime``, ``sometime-after``) is collected in
        ``_owed[h]`` and required together with the goal.
        """
        no = z3.BoolVal(False)
        owed: list[z3.BoolRef] = []
        if self.g.constraints:
            self._remembered.append([])
        for i, constraint in enumerate(self.g.constraints):
            for b in range(self.B):
                name = f"c{i}.{b}"
                if constraint.is_false():
                    self.add(no)
                    continue
                phi = self.expr(constraint.arg(0), h, b)
                memory = self._memory[i]
                if constraint.is_always():
                    self.add(phi)
                elif constraint.is_sometime():
                    (seen,) = memory or (no,)
                    self._memory[i] = (self._remember(name, z3.Or(seen, phi)),)
                elif constraint.is_at_most_once():
                    # once phi has held and stopped holding, it never holds again
                    seen, over = memory or (no, no)
                    self.add(z3.Implies(over, z3.Not(phi)))
                    self._memory[i] = (
                        self._remember(name, z3.Or(seen, phi)),
                        self._remember(name + ".over", z3.Or(over, z3.And(seen, z3.Not(phi)))),
                    )
                elif constraint.is_sometime_before():
                    # phi needs psi in a strictly earlier state
                    (seen_psi,) = memory or (no,)
                    self.add(z3.Implies(phi, seen_psi))
                    psi = self.expr(constraint.arg(1), h, b)
                    self._memory[i] = (self._remember(name, z3.Or(seen_psi, psi)),)
                else:  # sometime-after: phi needs psi in the same or a later state
                    (pending,) = memory or (no,)
                    psi = self.expr(constraint.arg(1), h, b)
                    self._memory[i] = (
                        self._remember(name, z3.And(z3.Or(pending, phi), z3.Not(psi))),
                    )
            if constraint.is_sometime():
                owed.append(self._memory[i][0])
            elif constraint.is_sometime_after():
                owed.append(z3.Not(self._memory[i][0]))
        self._owed.append(owed)

    # -- goal -------------------------------------------------

    def _goal_at(self, H: int) -> list[z3.BoolRef]:
        last = H - 1
        parts = [self.expr(goal, last, self.B - 1) for goal in self.g.goals]
        parts += [z3.Not(self.run[d.id][last]) for d in self.g.durative_actions]
        return parts + self._owed[last]

    # -- search -------------------------------------------------------------

    def goal_assumption(self, H: int) -> z3.BoolRef:
        """A fresh literal implying the goal at the last of ``H`` happenings."""
        if self._goal is not None and self._goal_horizon == H:
            return self._goal
        goal = z3.Bool(f"goal@{H}")
        self.add(z3.Implies(goal, z3_and(self._goal_at(H))))
        self._goal, self._goal_horizon = goal, H
        return goal

    def require(self, H: int, constraint: z3.BoolRef) -> None:
        """Ask ``constraint`` of the plans with ``H`` happenings, and of no longer one."""
        self.add(z3.Implies(self.goal_assumption(H), constraint))

    def _ask(self, solver: z3.Solver, goal: z3.BoolRef) -> z3.CheckSatResult:
        if self.timeout is not None:
            solver.set("timeout", max(1, int(self.timeout * 1000)))
        self._answered_by = solver
        return solver.check(goal)

    def check(self, H: int | None = None) -> z3.CheckSatResult:
        """Check whether a plan with ``H`` happenings exists.

        With the default solver an *unknown* answer that is not a timeout is
        retried with the ``qfnra-nlsat`` tactic, which is complete for
        non-linear real arithmetic.
        """
        H = self.H if H is None else H
        if H > self.H:
            self.encode(H)
        goal = self.goal_assumption(H)
        result = self._ask(self.solver, goal)
        if result == z3.unknown and self.opt.solver == "default":
            reason = self.solver.reason_unknown()
            if "timeout" not in reason and "canceled" not in reason:
                fallback = z3.Tactic("qfnra-nlsat").solver()
                fallback.add(*self.solver.assertions())
                result = self._ask(fallback, goal)
        return result

    def reason_unknown(self) -> str:
        return self._answered_by.reason_unknown()

    def model(self) -> z3.ModelRef:
        return self._answered_by.model()

    def to_smt2(self, H: int) -> str:
        """The encoding for ``H`` happenings, with the goal asserted, in SMT-LIB 2."""
        self.encode(H)
        self.solver.push()
        self.solver.add(self.goal_assumption(H))
        text = self.solver.to_smt2()
        self.solver.pop()
        return text


def model_value(model: z3.ModelRef, var: z3.ExprRef) -> Fraction | bool:
    """Read a variable from a z3 model as a Python value."""
    value = model.eval(var, model_completion=True)
    if z3.is_bool(value):
        return z3.is_true(value)
    if z3.is_algebraic_value(value):  # irrational: a 20 decimal digit approximation
        value = value.approx(20)
    return value.as_fraction()
