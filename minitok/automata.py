"""Parts A3/A4 — Finite automata models, determinization, and the scanner.

Data model (plain Python, no external deps):

  - An NFA is a set of states with transitions
        nfa.transitions[state][symbol] -> set of states
    symbol is a single character, or EPS (epsilon).
  - A DFA has a total transition function
        dfa.transitions[state][symbol] -> state
  - Accepting states of a tokenizer DFA are *labeled* with the token-class
    name they recognize (dfa.accepts[state] == "IDENT"), because one DFA
    serves the whole token specification.

The scanner performs MAXIMAL MUNCH (longest match wins) with PRIORITY
tie-breaking: among equally-long matches at the same position, the token
class declared earliest in the spec wins.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .spec import TokenSpec

EPS = ""  # epsilon-transition marker


class ScanError(ValueError):
    """Raised when no token class matches at the current input position.

    `position` is the 0-based character offset of the failure."""

    def __init__(self, message: str, position: int):
        super().__init__(message)
        self.position = position


@dataclass
class NFA:
    states: set[int] = field(default_factory=set)
    alphabet: set[str] = field(default_factory=set)  # excludes EPS
    transitions: dict[int, dict[str, set[int]]] = field(default_factory=dict)
    start: int = 0
    accepts: set[int] = field(default_factory=set)

    def simulate(self, s: str) -> bool:
        """True iff this NFA accepts string s (on-the-fly subset simulation
        with epsilon closures). Must handle epsilon cycles."""
        # Sipser §1.2 NFA computation: start from E({q0}) and advance E(delta(R, ch)).
        current = eps_closure(self, {self.start})
        for ch in s:
            moved: set[int] = set()
            for state in current:
                moved |= self.transitions.get(state, {}).get(ch, set())
            current = eps_closure(self, moved)
            if not current:
                return False
        return bool(current & self.accepts)


@dataclass
class DFA:
    states: set[int] = field(default_factory=set)
    alphabet: set[str] = field(default_factory=set)
    transitions: dict[int, dict[str, int]] = field(default_factory=dict)
    start: int = 0
    # tokenizer DFAs label accepting states with token-class names:
    accepts: dict[int, str] = field(default_factory=dict)

    def simulate(self, s: str) -> str | None:
        """Return the accepting label for s, or None if rejected/incomplete."""
        # Sipser §1.1 deterministic walk: one next state per input symbol.
        state = self.start
        for ch in s:
            nxt = self.transitions.get(state, {}).get(ch)
            if nxt is None:
                return None
            state = nxt
        return self.accepts.get(state)


@dataclass
class Token:
    type: str
    lexeme: str
    position: int  # 0-based offset of the first character of the lexeme


def eps_closure(nfa: NFA, states: set[int]) -> set[int]:
    """Epsilon closure of a set of NFA states."""
    # Sipser §1.2 E(R): DFS over EPS edges; 'closure' visited set prevents infinite loops on cycles.
    closure = set(states)
    stack = list(states)
    while stack:
        state = stack.pop()
        for target in nfa.transitions.get(state, {}).get(EPS, ()):
            if target not in closure:
                closure.add(target)
                stack.append(target)
    return closure


def determinize(nfa: NFA, label_of: dict[int, str], priority: list[str]) -> DFA:
    """Subset construction (Sipser §1.2) producing a tokenizer DFA.

    Design choice: transitions leading to the empty NFA subset (dead state)
    are omitted from `dfa.transitions`; a missing transition means reject/stop.
    """
    rank = {name: i for i, name in enumerate(priority)}
    # DFA start state corresponds to E({nfa.start}) (Sipser Theorem 1.39).
    start_subset = frozenset(eps_closure(nfa, {nfa.start}))

    subset_to_id: dict[frozenset[int], int] = {start_subset: 0}
    queue: deque[frozenset[int]] = deque([start_subset])
    dfa = DFA(states={0}, alphabet=set(nfa.alphabet), start=0, transitions={0: {}})
    sorted_alphabet = sorted(nfa.alphabet)

    while queue:
        current = queue.popleft()
        cur_id = subset_to_id[current]
        dfa.transitions.setdefault(cur_id, {})

        # Priority tie-breaking: if multiple NFA accept states lie in this DFA state,
        # assign the label declared earliest in the spec (lowest rank index).
        labels = [label_of[q] for q in current if q in label_of]
        if labels:
            dfa.accepts[cur_id] = min(labels, key=lambda name: rank.get(name, len(rank)))

        # Compute delta'(R, ch) = E(union_{q in R} delta(q, ch)) for each symbol.
        for ch in sorted_alphabet:
            moved: set[int] = set()
            for q in current:
                moved |= nfa.transitions.get(q, {}).get(ch, set())
            if not moved:
                continue  # Empty subset (dead state) transitions are omitted.

            target = frozenset(eps_closure(nfa, moved))
            if target not in subset_to_id:
                new_id = len(subset_to_id)
                subset_to_id[target] = new_id
                dfa.states.add(new_id)
                dfa.transitions[new_id] = {}
                queue.append(target)

            dfa.transitions[cur_id][ch] = subset_to_id[target]

    return dfa


def build_token_dfa(spec: "TokenSpec") -> DFA:
    """Compile every token class of the spec into one combined DFA.

    Steps: compile each class regex to an NFA (regex_compiler), union the
    NFAs with a new start state and epsilon edges, then determinize with
    per-class labels and spec-order priority.
    """
    from .regex_compiler import compile_regex

    # Union all token NFAs under a single new start state 0 via epsilon edges.
    combined = NFA(states={0}, start=0, transitions={0: {EPS: set()}})
    label_of: dict[int, str] = {}
    next_id = 1

    for token_cls in spec.tokens:
        sub_nfa = compile_regex(token_cls.regex)
        state_map: dict[int, int] = {}

        # Offset state IDs so sub-NFAs never collide in the combined machine.
        for old_state in sorted(sub_nfa.states):
            state_map[old_state] = next_id
            combined.states.add(next_id)
            combined.transitions[next_id] = {}
            next_id += 1

        combined.alphabet |= sub_nfa.alphabet
        combined.transitions[0][EPS].add(state_map[sub_nfa.start])

        for src, edges in sub_nfa.transitions.items():
            mapped_src = state_map[src]
            for sym, targets in edges.items():
                combined.transitions[mapped_src].setdefault(sym, set()).update(
                    state_map[dst] for dst in targets
                )

        # Record which token class each accepting state recognizes.
        for acc in sub_nfa.accepts:
            mapped_acc = state_map[acc]
            combined.accepts.add(mapped_acc)
            label_of[mapped_acc] = token_cls.name

    return determinize(combined, label_of, spec.names)


def _get_skip_classes(spec: object) -> set[str]:
    if spec is None:
        return set()
    if hasattr(spec, "tokens"):
        return {tc.name for tc in spec.tokens if getattr(tc, "skip", False)}
    if isinstance(spec, (set, list, tuple)):
        return {
            item if isinstance(item, str) else item.name
            for item in spec
            if isinstance(item, str) or getattr(item, "skip", False)
        }
    return set()


def scan(dfa: DFA, spec: "TokenSpec", text: str) -> list[Token]:
    """Tokenize `text` by repeated maximal munch from the DFA start state."""
    skip_classes = _get_skip_classes(spec)
    tokens: list[Token] = []
    pos = 0
    n = len(text)

    while pos < n:
        state = dfa.start
        last_label: str | None = None
        last_end = pos
        i = pos

        # Maximal munch: walk as far as possible and remember the last accepting state.
        while i < n:
            nxt = dfa.transitions.get(state, {}).get(text[i])
            if nxt is None:
                break
            state = nxt
            i += 1
            label = dfa.accepts.get(state)
            if label is not None:
                last_label = label
                last_end = i

        # If no accepting state was reached, no valid token starts at 'pos'.
        if last_label is None:
            raise ScanError(f"no token at position {pos}", pos)

        # Emit token unless its class is marked 'skip: true' (e.g. whitespace).
        if last_label not in skip_classes:
            tokens.append(Token(last_label, text[pos:last_end], pos))

        pos = last_end

    return tokens