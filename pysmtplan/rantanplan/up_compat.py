"""What Unified Planning may lack.

Arrays, sets and integer-range variables exist only in an extended Unified
Planning. On the official one no problem can have them, so every test for one
says no, and the rest of the planner works as it is.
"""
import inspect

from unified_planning.io import PDDLReader
from unified_planning.model import FNode, ProblemKind, Type
from unified_planning.model.operators import OperatorKind
from unified_planning.model.problem_kind import FEATURES

try:
    from unified_planning.model.int_variable import IntVariable
    EXTENDED = True
except ImportError:
    EXTENDED = False

    class IntVariable:  # type: ignore[no-redef]
        """Nothing is an instance of this."""

KNOWN_FEATURES = frozenset(feature for group in FEATURES.values() for feature in group)


def _no(self) -> bool:
    return False


for _cls, _names in ((Type, ("is_array_type", "is_set_type")),
                     (FNode, ("is_int_variable_exp", "is_array_constant")),
                     (ProblemKind, ("has_array_fluents", "has_set_fluents"))):
    for _name in _names:
        if not hasattr(_cls, _name):
            setattr(_cls, _name, _no)


def operator_kind(name: str):
    """The OperatorKind of that name, or None."""
    return OperatorKind.__members__.get(name)


def pddl_reader() -> PDDLReader:
    """Unified Planning's own reader. Newer versions prefer another by default."""
    if "force_up_pddl_reader" in inspect.signature(PDDLReader.__init__).parameters:
        return PDDLReader(force_up_pddl_reader=True)
    return PDDLReader()
