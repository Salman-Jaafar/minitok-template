r"""Part A1 — Token specification loader and validator.

A token specification is a JSON object:

{
  "tokens": [
    {"name": "WS",    "regex": "( |\t|\n)*",        "skip": true},
    {"name": "FLOAT", "regex": "<digit>*.<digit>*", "skip": false},
    {"name": "INT",   "regex": "<digit>*",          "skip": false},
    {"name": "IDENT", "regex": "<letter>|<letter>(<letter>|<digit>|_)*", "skip": false},
    {"name": "OP",    "regex": "==|=|\\+|\\-|\\*|/|<|>", "skip": false}
  ]
}

(The examples above are JSON text: "\\*" in the JSON file is the two-character
regex \* after JSON decoding, and "\t" / "\n" are real tab / newline chars.)

Regex syntax (a small extension of Sipser §1.3):
  literals          any character that is not an operator ( | * ( ) \ ) stands
                    for itself, e.g. letters, digits, space, _ . + - / = < >
  \c                escape: a backslash followed by ANY character c is the
                    literal c (\* is a literal asterisk, \( a literal paren,
                    \+ and \- are simply + and -)
  <letter>          shorthand class: a-z A-Z
  <digit>           shorthand class: 0-9
  <name>            '<' followed by one or more letters and then '>' is a
                    shorthand class; any name other than letter/digit is an
                    error (e.g. <word>). A '<' NOT of this form (as in "<|>"
                    or "<=") is a literal '<'.
  a|b               union
  ab                concatenation
  a*                Kleene star (in this spec: ONE or more repetitions, i.e.
                    the regular operation a(a)*  — "plus" — because a token
                    must be non-empty; see README §A2)
  ( ... )           grouping
  Precedence: * > concatenation > |

`skip: true` token classes (typically whitespace/comments) are recognized
and discarded by the scanner instead of being emitted.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


class SpecError(ValueError):
    """Raised when a token specification is invalid."""


@dataclass
class TokenClass:
    name: str
    regex: str
    skip: bool = False


@dataclass
class TokenSpec:
    tokens: list[TokenClass] = field(default_factory=list)

    @property
    def names(self) -> list[str]:
        return [t.name for t in self.tokens]


# Only <letter> and <digit> are valid shorthand classes per the spec.
VALID_SHORTHANDS = {"letter", "digit"}


def _check_regex(name: str, regex: str) -> None:
    """Raise SpecError if `regex` has invalid syntax or can match the empty string."""

    def fail(reason: str) -> None:
        raise SpecError(f"Token '{name}': {reason}")

    if regex == "":
        fail("regex cannot be empty")

    # Key invariant (Sipser §1.3 + spec rule): '*' means one-or-more (a+), so atoms
    # and '*' never match epsilon. A regex can match epsilon ONLY if a group '()'
    # or union branch ('|a', 'a|', 'a||b') is empty. Each stack entry tracks
    # whether the current parenthesized branch has seen at least one item.
    has_item = [False]
    i = 0

    while i < len(regex):
        ch = regex[i]

        # Escape rule: '\c' treats ANY following char c as a single literal.
        if ch == "\\":
            if i + 1 >= len(regex):
                fail("trailing backslash in regex")
            has_item[-1] = True
            i += 2

        # Shorthand rule: '<letters>' is a class (only 'letter' or 'digit' allowed);
        # any other '<' (such as '<=' or '<|>') is treated as a literal '<'.
        elif ch == "<":
            end = i + 1
            while end < len(regex) and regex[end].isalpha():
                end += 1
            if end > i + 1 and end < len(regex) and regex[end] == ">":
                shorthand = regex[i + 1 : end]
                if shorthand not in VALID_SHORTHANDS:
                    fail(f"unknown shorthand class <{shorthand}>")
                i = end + 1
            else:
                i += 1
            has_item[-1] = True

        # Open group: push a fresh branch tracker onto the stack.
        elif ch == "(":
            has_item.append(False)
            i += 1

        # Close group: ensure matching '(' exists and the group wasn't empty.
        elif ch == ")":
            if len(has_item) == 1:
                fail("unbalanced parentheses: extra ')'")
            if not has_item.pop():
                fail("empty group or alternative can match the empty string")
            has_item[-1] = True  # Completed group counts as one item in outer scope.
            i += 1

        # Union '|': current branch must be non-empty; reset tracker for next branch.
        elif ch == "|":
            if not has_item[-1]:
                fail("empty alternative before '|' can match the empty string")
            has_item[-1] = False
            i += 1

        # Postfix '+': requires a preceding operand to repeat.
        elif ch == "*":
            if not has_item[-1]:
                fail("'*' has nothing to repeat")
            i += 1

        # Any non-operator character is a literal item.
        else:
            has_item[-1] = True
            i += 1

    if len(has_item) > 1:
        fail("unbalanced parentheses: missing ')'")
    if not has_item[-1]:
        fail("empty alternative at end of regex can match the empty string")


def load_spec(source: str | Path) -> TokenSpec:
    """Load and validate a token specification from a JSON file path or a
    JSON string.

    How to tell them apart: a `Path` object is always a file path. A `str`
    whose first non-whitespace character is '{' is JSON text; any other
    `str` is a file path. (So "{not json" is malformed JSON -> SpecError,
    and a missing file may raise OSError or SpecError.)

    Must raise SpecError (with a helpful message) for:
    - malformed JSON
    - missing/empty "tokens" list
    - duplicate token names
    - empty regex strings
    - regexes that can match the empty string (tokens must be non-empty)
    - unknown shorthand classes or unbalanced parentheses

    Returns a TokenSpec preserving the declared order (order defines
    priority for maximal-munch tie-breaking: earlier = higher priority).
    """
    # Distinguish raw JSON text (starts with '{') from a filesystem path.
    if isinstance(source, str) and source.lstrip().startswith("{"):
        raw_text = source
    elif isinstance(source, (str, Path)):
        try:
            raw_text = Path(source).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            raise SpecError(f"Cannot read spec file '{source}': {exc}") from exc
    else:
        raise SpecError("Specification source must be a file path or JSON string.")

    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise SpecError(f"Malformed JSON: {exc}") from exc

    if not isinstance(data, dict):
        raise SpecError("Specification root must be a JSON object.")

    entries = data.get("tokens")
    if not isinstance(entries, list) or not entries:
        raise SpecError("'tokens' must be a non-empty list.")

    tokens: list[TokenClass] = []
    seen_names: set[str] = set()

    # Validate each token entry while preserving JSON order (= priority order).
    for idx, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise SpecError(f"Token entry #{idx} must be a JSON object.")

        name = entry.get("name")
        regex = entry.get("regex")
        skip = entry.get("skip", False)

        if not isinstance(name, str) or not name.strip():
            raise SpecError(f"Token entry #{idx} must have a non-empty string 'name'.")
        if name in seen_names:
            raise SpecError(f"Duplicate token name '{name}'.")
        seen_names.add(name)

        if not isinstance(regex, str):
            raise SpecError(f"Token '{name}' must have a string 'regex'.")
        if not isinstance(skip, bool):
            raise SpecError(f"Token '{name}': 'skip' must be a boolean.")

        _check_regex(name, regex)
        tokens.append(TokenClass(name=name, regex=regex, skip=skip))

    return TokenSpec(tokens=tokens)