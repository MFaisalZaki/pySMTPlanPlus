"""Loading PDDL+ domains and problems with unified-planning.

The heavy lifting is done by :class:`unified_planning.io.PDDLReader`, which
understands the PDDL+ constructs SMTPlan works with (durative actions,
numeric fluents, continuous effects written with ``#t``, ``:process``,
``:event`` and timed initial literals).

Its grammar is stricter than the VAL parser used by the original SMTPlan on
a few points, so :func:`normalize_domain_text` rewrites the text before
parsing.  Every rewrite is purely syntactic:

* CRLF line endings are converted to LF and ``;`` comments are removed.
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

from unified_planning.io import PDDLReader
from unified_planning.model import Problem

from .errors import PDDLLoadError

_HEADER_KEYWORDS = ("requirements", "types", "constants", "predicates", "functions")
_ACTION_KEYWORDS = ("action", "durative-action", "derived")
_STRUCTURE_RANK = {
    **{k: 0 for k in _HEADER_KEYWORDS},
    **{k: 1 for k in _ACTION_KEYWORDS},
    "process": 2,
    "event": 3,
}


def strip_comments(text: str) -> str:
    """Remove ``;`` line comments and normalise line endings."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return "\n".join(line.split(";", 1)[0] for line in text.split("\n"))


def _matching_paren(text: str, start: int) -> int:
    """Index of the parenthesis closing the one opened at ``start``."""
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "(":
            depth += 1
        elif text[i] == ")":
            depth -= 1
            if depth == 0:
                return i
    raise PDDLLoadError("unbalanced parentheses in PDDL text")


def collapse_variable_spaces(text: str) -> str:
    """Rewrite ``? name`` as ``?name``."""
    return re.sub(r"\?\s+([A-Za-z_])", r"?\1", text)


def rewrite_single_bound_durations(text: str) -> str:
    """Turn ``:duration (<= ?duration e)`` into a two-sided constraint."""
    pattern = re.compile(r":duration\s*\(\s*<=\s*\?duration\b", re.IGNORECASE)
    out: list[str] = []
    pos = 0
    while True:
        match = pattern.search(text, pos)
        if match is None:
            out.append(text[pos:])
            return "".join(out)
        open_idx = text.index("(", match.start())
        close_idx = _matching_paren(text, open_idx)
        constraint = text[open_idx : close_idx + 1]
        out.append(text[pos : match.start()])
        out.append(f":duration (and (>= ?duration 0) {constraint})")
        pos = close_idx + 1


def _split_top_level(body: str) -> list[str]:
    """Split the inside of a ``(define ...)`` into its top-level s-expressions."""
    parts: list[str] = []
    i = 0
    while i < len(body):
        if body[i] == "(":
            j = _matching_paren(body, i)
            parts.append(body[i : j + 1])
            i = j + 1
        elif body[i].isspace():
            i += 1
        else:
            raise PDDLLoadError(f"unexpected token near: {body[i : i + 30]!r}")
    return parts


def reorder_domain_structures(text: str) -> str:
    """Sort top-level domain structures: header, actions, processes, events."""
    match = re.search(r"\(\s*define\s*\(\s*domain\b", text, re.IGNORECASE)
    if match is None:
        return text
    define_open = match.start()
    define_close = _matching_paren(text, define_open)
    name_open = text.index("(", define_open + 1)
    name_close = _matching_paren(text, name_open)
    header = text[define_open : name_close + 1]
    body = text[name_close + 1 : define_close]
    structures = _split_top_level(body)

    def rank(structure: str) -> int:
        keyword = re.match(r"\(\s*:([A-Za-z-]+)", structure)
        if keyword is None:
            return 1
        return _STRUCTURE_RANK.get(keyword.group(1).lower(), 1)

    ordered = sorted(structures, key=rank)  # sorted() is stable
    rebuilt = header + "\n" + "\n".join(ordered) + "\n)"
    return text[:define_open] + rebuilt + text[define_close + 1 :]


def normalize_domain_text(text: str) -> str:
    """Apply every syntactic rewrite the reader needs, see module docstring."""
    text = strip_comments(text)
    text = collapse_variable_spaces(text)
    text = rewrite_single_bound_durations(text)
    text = reorder_domain_structures(text)
    return text


def normalize_problem_text(text: str) -> str:
    """Rewrites that apply to problem files."""
    text = strip_comments(text)
    text = collapse_variable_spaces(text)
    return text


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
