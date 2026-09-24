"""Plan representation and formatting."""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction

Number = Fraction | float | int


def format_number(value: Number) -> str:
    """Format a number the way plan validators expect (``10.0``, ``0.1``)."""
    if isinstance(value, Fraction) and value.denominator == 1:
        return f"{value.numerator}.0"
    text = f"{float(value):.6f}".rstrip("0")
    if text.endswith("."):
        text += "0"
    return text


@dataclass(frozen=True)
class PlanStep:
    """One action of the plan."""

    time: Number
    name: str
    parameters: tuple[str, ...] = ()
    duration: Number | None = None

    def __str__(self) -> str:
        head = " ".join((self.name, *self.parameters))
        line = f"{format_number(self.time)}: ({head})"
        if self.duration is not None:
            line += f" [{format_number(self.duration)}]"
        return line


@dataclass(frozen=True)
class HappeningTrace:
    """Debug information about a single happening of the found model."""

    index: int
    time: Number
    events: tuple[str, ...] = ()
    running: tuple[str, ...] = ()
    ended: tuple[str, ...] = ()
    literals: tuple[str, ...] = ()
    values: tuple[tuple[str, Number], ...] = ()


@dataclass
class Plan:
    """A temporal plan found by the planner."""

    steps: list[PlanStep] = field(default_factory=list)
    happenings: int = 0
    trace: list[HappeningTrace] = field(default_factory=list)

    @property
    def makespan(self) -> Number:
        end = 0
        for step in self.steps:
            finish = step.time + (step.duration or 0)
            end = max(end, finish)
        return end

    def to_pddl(self) -> str:
        """The plan in the ``time: (action) [duration]`` format used by VAL."""
        return "\n".join(str(step) for step in self.steps)

    def __str__(self) -> str:
        return self.to_pddl()

    def __len__(self) -> int:
        return len(self.steps)
