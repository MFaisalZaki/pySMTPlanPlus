"""Command line interface mirroring the original ``SMTPlan`` binary."""

from __future__ import annotations

import argparse
import sys
import warnings
from fractions import Fraction

from .errors import PySMTPlanError
from .options import ENGINES, PlannerOptions
from .planner import Planner


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pysmtplan",
        description="PDDL+ planning through compilation to SMT (a Python port of SMTPlan+).",
    )
    parser.add_argument("domain", help="PDDL+ domain file")
    parser.add_argument("problem", help="PDDL+ problem file")
    parser.add_argument(
        "--engine",
        choices=ENGINES,
        default="auto",
        help="what makes the encoding: the C++ core of RanTanPlan, this package's own Python "
        "encoder, or (auto, the default) the first unless it cannot do what is asked or is much "
        "slower at it",
    )
    parser.add_argument(
        "-l",
        "--lower",
        type=int,
        default=1,
        metavar="N",
        help="begin iterative deepening at an encoding with N happenings (default 1)",
    )
    parser.add_argument(
        "-u",
        "--upper",
        type=int,
        default=-1,
        metavar="N",
        help="run iterative deepening until N happenings; -1 for unlimited (default -1)",
    )
    parser.add_argument(
        "-c",
        "--cascade",
        type=int,
        default=2,
        metavar="N",
        help="limit the length of the concurrent cascading event and action chain (default 2)",
    )
    parser.add_argument(
        "-s",
        "--step",
        type=int,
        default=1,
        metavar="N",
        help="iteratively deepen with a step size of N (default 1)",
    )
    parser.add_argument(
        "-n",
        "--no-solve",
        action="store_true",
        help="do not solve: print the encoding for the lower bound in SMT-LIB 2 and exit",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="print timings to stderr")
    parser.add_argument("-d", "--debug", action="store_true", help="print the state trace")
    parser.add_argument(
        "--epsilon",
        type=Fraction,
        default=Fraction(1, 10),
        metavar="E",
        help="minimum gap between happenings (default 1/10)",
    )
    parser.add_argument(
        "--solver",
        choices=("default", "qfnra-nlsat"),
        default="default",
        help="z3 solver: the general solver (default, falls back to nlsat on 'unknown') "
        "or the qfnra-nlsat tactic used by the original",
    )
    parser.add_argument(
        "--flows",
        choices=("sum", "cases"),
        default="sum",
        help="flow encoding: one guarded term per operator (default) or, as in the "
        "original, one implication per combination of running operators",
    )
    parser.add_argument(
        "--sequential",
        action="store_true",
        help="start at most one action at each happening",
    )
    parser.add_argument(
        "--undefined-numeric",
        type=Fraction,
        default=None,
        metavar="V",
        help="initial value for numeric fluents the problem leaves undefined "
        "(default: leave them unconstrained, as the original does)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        metavar="S",
        help="overall time limit in seconds",
    )
    parser.add_argument("--seed", type=int, default=None, help="random seed for z3")
    parser.add_argument(
        "--no-normalize",
        action="store_true",
        help="pass the PDDL text to the parser without syntactic normalisation",
    )
    parser.add_argument("-o", "--output", metavar="FILE", help="write the plan to FILE")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    options = PlannerOptions(
        lower_bound=args.lower,
        upper_bound=None if args.upper < 0 else args.upper,
        step_size=args.step,
        cascade_bound=args.cascade,
        min_happening_gap=args.epsilon,
        solver=args.solver,
        flow_encoding=args.flows,
        sequential=args.sequential,
        undefined_numeric_default=args.undefined_numeric,
        time_limit=args.timeout,
        random_seed=args.seed,
        normalize_pddl=not args.no_normalize,
        verbose=args.verbose,
        debug=args.debug,
        engine=args.engine,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore" if not args.verbose else "default")
        try:
            planner = Planner.from_files(args.domain, args.problem, options)
            if args.no_solve:
                print(planner.to_smt2())
                return 0
            result = planner.solve()
        except PySMTPlanError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

    if result.plan is None:
        if result.timed_out:
            print(f"Timed out after {result.elapsed:.1f} seconds", file=sys.stderr)
            return 3
        upper = args.upper if args.upper >= 0 else result.happenings_tried[-1]
        print(f"No plan found in {upper} happenings")
        return 1

    text = planner.format_plan(result.plan)
    print(text, end="")
    if args.output:
        with open(args.output, "w") as handle:
            handle.write(text)
    if args.debug:
        for happening in result.trace:
            print(f"--- happening {happening.index} at {float(happening.time):g}")
            if happening.events:
                print("  events:  ", ", ".join(happening.events))
            if happening.running:
                print("  running: ", ", ".join(happening.running))
            if happening.ended:
                print("  ended:   ", ", ".join(happening.ended))
            print("  literals:", ", ".join(happening.literals) or "-")
            print(
                "  values:  ",
                ", ".join(f"{name}={float(v):g}" for name, v in happening.values) or "-",
            )
    if args.verbose:
        makespan = max((t + (d or 0) for t, _, d in result.plan.timed_actions), default=0)
        print(f"; happenings: {result.happenings}, makespan: {float(makespan):g}", file=sys.stderr)
    return 0
