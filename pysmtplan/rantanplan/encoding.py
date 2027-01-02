"""The SMT formula of a problem, as z3 expressions, for a caller that searches
by itself: to add constraints of its own, to ask for plan after plan, and to
keep one solver through it all.

    encoding = Encoding(problem)
    solver = z3.Solver()
    for horizon in range(1, 10):
        solver.add(encoding.extend())
        if solver.check(encoding.goal()) == z3.sat:
            ...

See developer-docs/encoding.md.
"""
import ctypes
from fractions import Fraction
from typing import List, NamedTuple, Optional, Tuple, Union

import z3
from unified_planning.exceptions import UPException
from unified_planning.model import Problem

from . import _rantanplan
from .planner_wrapper import RantanPlanPlanner


class Step(NamedTuple):
    """A ground action as the encoding has it."""
    name: str                  # of the problem's own action
    arguments: Tuple[str, ...]
    part: str                  # "whole", or "start" or "end" of a durative one


class Encoding:
    """Every plan of `horizon` steps of the problem (happenings, with
    continuous time; each may be empty) is a model of what the calls of
    extend() returned together with goal(), and every model is a plan.

    Every fluent and every action that can ever apply is there, whether or not
    a plan needs it. A fluent that never changes is no variable, and so not
    among `atoms`.

    :param strategy: one without propagators, such as ``seq``, ``f`` or ``e``.
    :param max_steps: the longest plan that the caller will ask for, if it
        knows. It lets `unsolvable` say that no plan is that short.
    :param ctx: the z3 context of the expressions, by default the main one.
    :raises UPException: on a problem the planner does not handle.
    """

    def __init__(self, problem: Problem, strategy: str = "f",
                 epsilon: Union[None, str, Fraction] = None,
                 event_rounds: Optional[int] = None,
                 max_steps: Optional[int] = None,
                 ctx: Optional[z3.Context] = None):
        self.ctx = ctx or z3.main_ctx()
        engine = RantanPlanPlanner(
            strategy=strategy, epsilon=epsilon, event_rounds=event_rounds,
            # No limit: the analysis ends by itself when nothing changes.
            max_steps=max_steps or 2**31 - 2, verbosity="silent")
        refused = engine._unsupported_result(problem)
        if refused is not None:
            raise UPException(refused.log_messages[0].message)
        # A copy: preparing a problem declares defaults in it.
        _, _, ir, lowered = engine._prepare_problem(problem.clone())
        try:
            self._encoding = _rantanplan.Encoding(ir, engine._build_args(lowered=lowered))
        except _rantanplan.UnsupportedProblemError as error:
            raise UPException(str(error)) from error

        self.horizon = 0
        self.unsolvable: bool = self._encoding.unsolvable
        """Whether no plan exists (of at most `max_steps` steps). Then there
        are no formulas, and `actions` and `atoms` are empty."""
        self.actions: List[Step] = []
        """What the elements of steps() are."""
        for name, *arguments in self._encoding.actions:
            part = "whole"
            if lowered is not None:
                role = lowered.roles[name]
                name, part = role.action.name, role.part
            self.actions.append(Step(name, tuple(arguments), part))
        self.atoms: List[Tuple[str, Tuple[str, ...]]] = [
            (name, tuple(arguments)) for name, *arguments in self._encoding.atoms]
        """What the elements of state() are: fluents and their arguments. With
        continuous time some are not the problem's own."""

    def extend(self) -> List[z3.BoolRef]:
        """Go to the next horizon, and return what has to hold from there on."""
        formulas = self._take(self._encoding.extend)
        self.horizon += 1
        return formulas

    def goal(self) -> z3.BoolRef:
        """The goal, at the current horizon."""
        return self._take(self._encoding.goal)[0]

    def state(self) -> List[z3.ExprRef]:
        """The state that the current horizon ends in; at horizon 0, the
        initial one. Numbers are all Int or all Real."""
        return self._take(self._encoding.state)

    def steps(self) -> List[z3.BoolRef]:
        """Whether each action happens in the last step."""
        return self._take(self._encoding.steps)

    def waiting(self) -> Optional[z3.ArithRef]:
        """The time between the last two happenings, 0 for the first; None in a
        problem without continuous time."""
        return next(iter(self._take(self._encoding.waiting)), None)

    def _take(self, method) -> list:
        context = ctypes.cast(self.ctx.ref(), ctypes.c_void_p).value
        address = ctypes.c_void_p(method(context))
        # Nothing may call z3 before AstVector has its reference.
        return list(z3.AstVector(z3.AstVectorObj.from_buffer_copy(address), self.ctx))
