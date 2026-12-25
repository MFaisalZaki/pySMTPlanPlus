"""Loading PDDL+ domains and problems with unified-planning.

The heavy lifting is done by :class:`unified_planning.io.PDDLReader`, which
understands the PDDL+ constructs SMTPlan works with (durative actions,
numeric fluents, continuous effects written with ``#t``, ``:process``,
``:event`` and timed initial literals).

Its grammar is stricter than the VAL parser used by the original SMTPlan on
a few points, so :func:`normalize_domain_text` rewrites the text before
parsing.  Every rewrite is purely syntactic, and the s-expressions are
matched with pyparsing (the library the reader itself is built on):

* ``? name`` (a stray space after the variable marker) becomes ``?name``.
* A single-bound duration constraint ``(<= ?duration e)`` becomes
  ``(and (>= ?duration 0) (<= ?duration e))``, which is equivalent because
  durations are positive anyway.
* Top-level domain structures are reordered so that actions and durative
  actions come before ``:process`` blocks, which come before ``:event``
  blocks, since the reader accepts them only in that order.
"""

from __future__ import annotations

import re
from pathlib import Path

import pyparsing as pp
from unified_planning.io import PDDLReader
from unified_planning.model import Problem

from .errors import PDDLLoadError

_STRUCTURE_RANK = {"action": 1, "durative-action": 1, "derived": 1, "process": 2, "event": 3}

_COMMENT = pp.Regex(r";[^\n]*")
# a balanced s-expression, as the text it was written as
_SEXPR = pp.original_text_for(pp.nested_expr(ignore_expr=_COMMENT))
_DURATION = pp.original_text_for(pp.CaselessLiteral(":duration") + _SEXPR)
_DURATION.add_parse_action(
    lambda tokens: re.sub(
        r"(?is)^(:duration\s*)(\(\s*<=\s*\?duration\b.*)$",
        r"\1(and (>= ?duration 0) \2)",
        tokens[0],
    )
)
_DOMAIN = (
    pp.original_text_for(pp.Literal("(") + pp.CaselessKeyword("define") + _SEXPR)("header")
    + pp.Group(pp.ZeroOrMore(_SEXPR))("structures")
    + pp.Suppress(")")
).ignore(_COMMENT)


def collapse_variable_spaces(text: str) -> str:
    """Rewrite ``? name`` as ``?name``."""
    return re.sub(r"\?\s+([A-Za-z_])", r"?\1", text)


def rewrite_single_bound_durations(text: str) -> str:
    """Turn ``:duration (<= ?duration e)`` into a two-sided constraint."""
    return _DURATION.transform_string(text)


def reorder_domain_structures(text: str) -> str:
    """Sort top-level domain structures: header, actions, processes, events."""
    try:
        domain = _DOMAIN.parse_string(text, parse_all=True)
    except pp.ParseException:
        return text  # not a well-formed domain: the reader reports what is wrong

    def rank(structure: str) -> int:
        keyword = re.match(r"\(\s*:([A-Za-z-]+)", structure)
        return _STRUCTURE_RANK.get(keyword.group(1).lower(), 0) if keyword else 1

    ordered = sorted(domain.structures, key=rank)  # sorted() is stable
    return "\n".join((domain.header, *ordered, ")"))


def normalize_domain_text(text: str) -> str:
    """Apply every syntactic rewrite the reader needs, see module docstring."""
    text = collapse_variable_spaces(text)
    text = rewrite_single_bound_durations(text)
    text = reorder_domain_structures(text)
    return text


def normalize_problem_text(text: str) -> str:
    """Rewrites that apply to problem files."""
    return collapse_variable_spaces(text)


def load_problem_from_strings(domain: str, problem: str, normalize: bool = True) -> Problem:
    """Parse a domain and a problem given as strings."""
    if normalize:
        domain = normalize_domain_text(domain)
        problem = normalize_problem_text(problem)
    try:
        return PDDLReader().parse_problem_string(domain, problem)
    except Exception as exc:  # pyparsing / UP raise many different types
        raise PDDLLoadError(f"could not parse PDDL: {exc}") from exc


def load_problem(
    domain_path: str | Path, problem_path: str | Path, normalize: bool = True
) -> Problem:
    """Parse a domain and a problem file into a unified-planning problem."""
    domain = Path(domain_path).read_text()
    problem = Path(problem_path).read_text()
    return load_problem_from_strings(domain, problem, normalize=normalize)
