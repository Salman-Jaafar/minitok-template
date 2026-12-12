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
from dataclasses import dataclass

from .automata import EPS, NFA


class RegexSyntaxError(ValueError):
    """Raised for malformed regular expressions."""


@dataclass
class _Node:
    """Suggested AST node. You may use your own representation."""

    kind: str  # 'literal' | 'class' | 'union' | 'concat' | 'plus'
    value: str = ""
    children: list["_Node"] | None = None


# Character expansions for the built-in shorthand classes.
_CHAR_CLASSES: dict[str, str] = {
    "letter": string.ascii_letters,  # a-z, A-Z
    "digit": string.digits,          # 0-9
}


class _RegexParser:
    """Recursive-descent parser enforcing Sipser §1.3 precedence: * > concat > |."""

    def __init__(self, pattern: str) -> None:
        if not isinstance(pattern, str) or pattern == "":
            raise RegexSyntaxError("Regular expression must be a non-empty string.")
        self.pattern = pattern
        self.pos = 0

    def parse(self) -> _Node:
        root = self._parse_union()
        # Ensure the entire string was consumed (catches stray closing ')').
        if self.pos < len(self.pattern):
            raise RegexSyntaxError(
                f"Unexpected character {self.pattern[self.pos]!r} at index {self.pos}."
            )
        return root

    def _parse_union(self) -> _Node:
        # Lowest precedence: union ('|') splits expressions into alternative branches.
        branches = [self._parse_concat()]
        while self.pos < len(self.pattern) and self.pattern[self.pos] == "|":
            self.pos += 1
            branches.append(self._parse_concat())
        return branches[0] if len(branches) == 1 else _Node("union", children=branches)

    def _parse_concat(self) -> _Node:
        # Middle precedence: adjacent items concatenate until '|', ')', or EOF.
        items: list[_Node] = []
        while self.pos < len(self.pattern) and self.pattern[self.pos] not in "|)":
            items.append(self._parse_repeat())
        if not items:
            raise RegexSyntaxError(f"Empty expression at index {self.pos}.")
        return items[0] if len(items) == 1 else _Node("concat", children=items)

    def _parse_repeat(self) -> _Node:
        # Highest precedence: postfix '*' binds tightly to a single atom (one-or-more).
        node = self._parse_atom()
        has_star = False
        while self.pos < len(self.pattern) and self.pattern[self.pos] == "*":
            self.pos += 1
            has_star = True
        return _Node("plus", children=[node]) if has_star else node

    def _parse_atom(self) -> _Node:
        if self.pos >= len(self.pattern):
            raise RegexSyntaxError("Unexpected end of regular expression.")

        ch = self.pattern[self.pos]

        # Parenthesized sub-expression overrides operator precedence.
        if ch == "(":
            open_pos = self.pos
            self.pos += 1
            inner = self._parse_union()
            if self.pos >= len(self.pattern) or self.pattern[self.pos] != ")":
                raise RegexSyntaxError(f"Unclosed '(' starting at index {open_pos}.")
            self.pos += 1
            return inner

        if ch in ")*":
            raise RegexSyntaxError(f"Unexpected operator {ch!r} at index {self.pos}.")

        # Escaped character: '\c' produces a literal node for character c.
        if ch == "\\":
            if self.pos + 1 >= len(self.pattern):
                raise RegexSyntaxError("Trailing backslash at end of regular expression.")
            escaped = self.pattern[self.pos + 1]
            self.pos += 2
            return _Node("literal", value=escaped)

        # Shorthand class '<letter>' or '<digit>'; non-class '<' falls through as literal.
        if ch == "<":
            end = self.pos + 1
            while end < len(self.pattern) and self.pattern[end].isalpha():
                end += 1
            if end > self.pos + 1 and end < len(self.pattern) and self.pattern[end] == ">":
                class_name = self.pattern[self.pos + 1 : end]
                if class_name not in _CHAR_CLASSES:
                    raise RegexSyntaxError(f"Unknown shorthand class <{class_name}>.")
                self.pos = end + 1
                return _Node("class", value=class_name)

        self.pos += 1
        return _Node("literal", value=ch)


class _ThompsonBuilder:
    """Inductive Thompson construction (Sipser §1.3, Theorem 1.54):
    every AST node compiles to an NFA fragment with 1 start and 1 accept state."""

    def __init__(self) -> None:
        self.num_states = 0
        self.alphabet: set[str] = set()
        self.transitions: dict[int, dict[str, set[int]]] = {}

    def new_state(self) -> int:
        state_id = self.num_states
        self.num_states += 1
        self.transitions[state_id] = {}
        return state_id

    def add_edge(self, src: int, symbol: str, dst: int) -> None:
        self.transitions[src].setdefault(symbol, set()).add(dst)
        # Alphabet Sigma excludes epsilon transitions (Sipser §1.2).
        if symbol != EPS:
            self.alphabet.add(symbol)

    def compile_node(self, node: _Node) -> tuple[int, int]:
        # Base case 1 (literal): start --value--> accept
        if node.kind == "literal":
            start, accept = self.new_state(), self.new_state()
            self.add_edge(start, node.value, accept)
            return start, accept

        # Base case 2 (class): start --ch--> accept for every char in class
        if node.kind == "class":
            start, accept = self.new_state(), self.new_state()
            for ch in _CHAR_CLASSES[node.value]:
                self.add_edge(start, ch, accept)
            return start, accept

        # Inductive concatenation (Sipser §1.3): link prev_accept --eps--> next_start
        if node.kind == "concat":
            assert node.children
            first_start, prev_accept = self.compile_node(node.children[0])
            for child in node.children[1:]:
                next_start, next_accept = self.compile_node(child)
                self.add_edge(prev_accept, EPS, next_start)
                prev_accept = next_accept
            return first_start, prev_accept

        # Inductive union (Sipser §1.3): new start/accept wired to all branches via eps
        if node.kind == "union":
            assert node.children
            start, accept = self.new_state(), self.new_state()
            for child in node.children:
                branch_start, branch_accept = self.compile_node(child)
                self.add_edge(start, EPS, branch_start)
                self.add_edge(branch_accept, EPS, accept)
            return start, accept

        # One-or-more repetition (R+ = R R*): loops inner_accept --eps--> inner_start
        # with NO bypass edge from start to accept so empty string is rejected.
        if node.kind == "plus":
            assert node.children and len(node.children) == 1
            inner_start, inner_accept = self.compile_node(node.children[0])
            start, accept = self.new_state(), self.new_state()
            self.add_edge(start, EPS, inner_start)
            self.add_edge(inner_accept, EPS, inner_start)
            self.add_edge(inner_accept, EPS, accept)
            return start, accept

        raise RegexSyntaxError(f"Unsupported AST node kind: {node.kind!r}")


def parse(regex: str) -> _Node:
    """Parse a regex string into an AST. Raise RegexSyntaxError on bad input."""
    return _RegexParser(regex).parse()


def compile_regex(regex: str) -> NFA:
    """Compile a regex string to an NFA (see automata.NFA for the model).

    The returned NFA must accept exactly the (non-empty) language of the
    regex, have exactly one start state and one accept state, and use
    epsilon transitions as needed (automata.EPS).
    """
    ast = parse(regex)
    builder = _ThompsonBuilder()
    start, accept = builder.compile_node(ast)
    return NFA(
        states=set(range(builder.num_states)),
        alphabet=builder.alphabet,
        transitions=builder.transitions,
        start=start,
        accepts={accept},
    )