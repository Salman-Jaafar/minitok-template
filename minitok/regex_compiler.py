"""Part A2 — Regular-expression compiler: regex -> NFA (Thompson's construction).

Grammar you must support (see spec.py for the surface syntax):

    union   := concat ('|' concat)*
    concat  := star+
    star    := atom '*'*
    atom    := LITERAL | CLASS | '(' union ')'
    CLASS   := '<letter>' | '<digit>'
    LITERAL := any non-operator char | backslash followed by any char
               (operators: | * ( ) and backslash; see spec.py for '<')

Design guidance:
  - Parse to an AST (or postfix) with correct precedence (* > concat > |).
  - Compile each AST node to an NFA fragment following Sipser's inductive
    construction (§1.3): one start state, one accept state per fragment.
  - Remember: postfix '*' in THIS spec means "one or more" (a+), so
    `a*` compiles as concat(a, closure(a)). Empty matches must be impossible.
"""

from __future__ import annotations

import string

from .automata import EPS, NFA


class RegexSyntaxError(ValueError):
    """Raised for malformed regular expressions."""


# Character expansions for built-in shorthand classes.
_SHORTHAND_CHARS: dict[str, str] = {
    "letter": string.ascii_letters,  # a-z, A-Z
    "digit": string.digits,          # 0-9
}

# Operator precedence table (Sipser §1.3): '*' > concatenation > '|'.
_PRECEDENCE: dict[str, int] = {
    "|": 1,
    "CONCAT": 2,
    "*": 3,
}


def _scan_tokens(regex: str) -> list[tuple[str, str]]:
    """Convert raw regex text into (kind, value) tokens."""
    if not isinstance(regex, str) or regex == "":
        raise RegexSyntaxError("Regular expression must be a non-empty string.")

    raw_tokens: list[tuple[str, str]] = []
    idx = 0
    length = len(regex)

    while idx < length:
        ch = regex[idx]

        # Escaped literal '\c'
        if ch == "\\":
            if idx + 1 >= length:
                raise RegexSyntaxError("Trailing backslash at end of regex.")
            raw_tokens.append(("LIT", regex[idx + 1]))
            idx += 2

        # Shorthand class '<letter>' / '<digit>' vs. literal '<' (e.g. '<=', '<|>')
        elif ch == "<":
            close = idx + 1
            while close < length and regex[close].isalpha():
                close += 1
            if close > idx + 1 and close < length and regex[close] == ">":
                cls_name = regex[idx + 1 : close]
                if cls_name not in _SHORTHAND_CHARS:
                    raise RegexSyntaxError(f"Unknown shorthand class <{cls_name}>.")
                raw_tokens.append(("CLASS", cls_name))
                idx = close + 1
            else:
                raw_tokens.append(("LIT", "<"))
                idx += 1

        elif ch in ("|", "*", "(", ")"):
            raw_tokens.append((ch, ch))
            idx += 1

        else:
            raw_tokens.append(("LIT", ch))
            idx += 1

    return raw_tokens


def _insert_explicit_concat(tokens: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Validate adjacency rules and insert explicit 'CONCAT' operators."""
    with_concat: list[tuple[str, str]] = []
    prev_kind: str | None = None

    for kind, val in tokens:
        if prev_kind is None:
            if kind in ("|", "*", ")"):
                raise RegexSyntaxError(f"Unexpected operator {val!r} at start of regex.")
        else:
            if prev_kind in ("(", "|") and kind in ("|", "*", ")"):
                raise RegexSyntaxError(f"Empty sub-expression before {val!r}.")
            # Implicit concatenation occurs between an operand-ender and operand-starter.
            if prev_kind in ("LIT", "CLASS", ")", "*") and kind in ("LIT", "CLASS", "("):
                with_concat.append(("CONCAT", ""))

        with_concat.append((kind, val))
        prev_kind = kind

    if prev_kind in ("(", "|"):
        raise RegexSyntaxError("Incomplete regular expression at end of input.")

    return with_concat


def parse(regex: str) -> list[tuple[str, str]]:
    """Convert `regex` to validated postfix (RPN) tokens via Shunting-Yard."""
    infix = _insert_explicit_concat(_scan_tokens(regex))
    output: list[tuple[str, str]] = []
    op_stack: list[tuple[str, str]] = []

    for kind, val in infix:
        if kind in ("LIT", "CLASS"):
            output.append((kind, val))
        elif kind == "(":
            op_stack.append((kind, val))
        elif kind == ")":
            while op_stack and op_stack[-1][0] != "(":
                output.append(op_stack.pop())
            if not op_stack:
                raise RegexSyntaxError("Unbalanced closing parenthesis ')'.")
            op_stack.pop()  # Discard matching '('
        else:
            # Pop higher-or-equal precedence operators before pushing current operator.
            prec = _PRECEDENCE[kind]
            while op_stack and op_stack[-1][0] in _PRECEDENCE and _PRECEDENCE[op_stack[-1][0]] >= prec:
                output.append(op_stack.pop())
            op_stack.append((kind, val))

    while op_stack:
        top = op_stack.pop()
        if top[0] == "(":
            raise RegexSyntaxError("Unclosed opening parenthesis '('.")
        output.append(top)

    return output


def compile_regex(regex: str) -> NFA:
    """Compile a regex string to a single-start, single-accept NFA (Sipser §1.3)."""
    postfix = parse(regex)
    transitions: dict[int, dict[str, set[int]]] = {}
    alphabet: set[str] = set()
    state_counter = 0

    def alloc_state() -> int:
        nonlocal state_counter
        sid = state_counter
        state_counter += 1
        transitions[sid] = {}
        return sid

    def link(src: int, symbol: str, dst: int) -> None:
        transitions[src].setdefault(symbol, set()).add(dst)
        if symbol != EPS:
            alphabet.add(symbol)

    # Evaluate postfix tokens using a stack of (fragment_start, fragment_accept) pairs.
    fragments: list[tuple[int, int]] = []

    for kind, val in postfix:
        if kind == "LIT":
            s, t = alloc_state(), alloc_state()
            link(s, val, t)
            fragments.append((s, t))

        elif kind == "CLASS":
            s, t = alloc_state(), alloc_state()
            for ch in _SHORTHAND_CHARS[val]:
                link(s, ch, t)
            fragments.append((s, t))

        elif kind == "CONCAT":
            s2, t2 = fragments.pop()
            s1, t1 = fragments.pop()
            link(t1, EPS, s2)
            fragments.append((s1, t2))

        elif kind == "|":
            s2, t2 = fragments.pop()
            s1, t1 = fragments.pop()
            s, t = alloc_state(), alloc_state()
            link(s, EPS, s1)
            link(s, EPS, s2)
            link(t1, EPS, t)
            link(t2, EPS, t)
            fragments.append((s, t))

        elif kind == "*":
            # One-or-more repetition (a+): loop back t1 --eps--> s1 with no epsilon bypass.
            s1, t1 = fragments.pop()
            s, t = alloc_state(), alloc_state()
            link(s, EPS, s1)
            link(t1, EPS, s1)
            link(t1, EPS, t)
            fragments.append((s, t))

    start, accept = fragments[0]
    return NFA(
        states=set(range(state_counter)),
        alphabet=alphabet,
        transitions=transitions,
        start=start,
        accepts={accept},
    )