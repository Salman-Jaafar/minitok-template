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
        # Sipser §1.2 subset simulation: track E(delta(active, ch)) per character.
        active = eps_closure(self, {self.start})
        for ch in s:
            if not active:
                return False
            stepped = {
                dst
                for st in active
                for dst in self.transitions.get(st, {}).get(ch, ())
            }
            active = eps_closure(self, stepped)
        return not active.isdisjoint(self.accepts)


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
        curr = self.start
        for ch in s:
            curr = self.transitions.get(curr, {}).get(ch)
            if curr is None:
                return None
        return self.accepts.get(curr)


@dataclass
class Token:
    type: str
    lexeme: str
    position: int  # 0-based offset of the first character of the lexeme


def eps_closure(nfa: NFA, states: set[int]) -> set[int]:
    """Epsilon closure E(R) of a set of NFA states (safe on epsilon cycles)."""
    visited: set[int] = set()
    pending = list(states)
    while pending:
        curr = pending.pop()
        if curr in visited:
            continue
        visited.add(curr)
        pending.extend(nfa.transitions.get(curr, {}).get(EPS, ()))
    return visited


def determinize(nfa: NFA, label_of: dict[int, str], priority: list[str]) -> DFA:
    """Subset construction (Sipser §1.2, Theorem 1.39) producing a tokenizer DFA.

    Design choice: transitions leading to the empty NFA subset (dead state)
    are omitted from `dfa.transitions`; a missing transition means reject/stop.
    """
    priority_order = {tok_name: idx for idx, tok_name in enumerate(priority)}

    def _choose_label(subset: frozenset[int]) -> str | None:
        # Highest-priority token class wins when multiple NFA accepts overlap.
        matched = [label_of[st] for st in subset if st in label_of]
        if not matched:
            return None
        return min(matched, key=lambda tok: priority_order.get(tok, len(priority_order)))

    initial = frozenset(eps_closure(nfa, {nfa.start}))
    state_ids: dict[frozenset[int], int] = {initial: 0}
    worklist: deque[frozenset[int]] = deque([initial])

    dfa_states: set[int] = {0}
    dfa_transitions: dict[int, dict[str, int]] = {0: {}}
    dfa_accepts: dict[int, str] = {}
    symbols = sorted(nfa.alphabet)

    while worklist:
        subset = worklist.popleft()
        src_id = state_ids[subset]
        chosen = _choose_label(subset)
        if chosen is not None:
            dfa_accepts[src_id] = chosen

        row: dict[str, int] = {}
        for sym in symbols:
            reachable = {
                dst
                for st in subset
                for dst in nfa.transitions.get(st, {}).get(sym, ())
            }
            if not reachable:
                continue  # Dead-state transitions are omitted.

            nxt_subset = frozenset(eps_closure(nfa, reachable))
            nxt_id = state_ids.get(nxt_subset)
            if nxt_id is None:
                nxt_id = len(state_ids)
                state_ids[nxt_subset] = nxt_id
                dfa_states.add(nxt_id)
                dfa_transitions[nxt_id] = {}
                worklist.append(nxt_subset)
            row[sym] = nxt_id

        dfa_transitions[src_id] = row

    return DFA(
        states=dfa_states,
        alphabet=set(nfa.alphabet),
        transitions=dfa_transitions,
        start=0,
        accepts=dfa_accepts,
    )


def build_token_dfa(spec: "TokenSpec") -> DFA:
    """Compile every token class of the spec into one combined DFA."""
    from .regex_compiler import compile_regex

    # Combine all per-class NFAs under shared start state 0 via epsilon edges.
    union_nfa = NFA(states={0}, start=0, transitions={0: {EPS: set()}})
    label_of: dict[int, str] = {}
    next_state = 1

    for token_cls in spec.tokens:
        part = compile_regex(token_cls.regex)
        remap = {old: next_state + idx for idx, old in enumerate(sorted(part.states))}
        next_state += len(part.states)

        union_nfa.states.update(remap.values())
        union_nfa.alphabet.update(part.alphabet)
        union_nfa.transitions[0][EPS].add(remap[part.start])

        for src, edges in part.transitions.items():
            union_nfa.transitions[remap[src]] = {
                sym: {remap[dst] for dst in targets}
                for sym, targets in edges.items()
            }

        for acc in part.accepts:
            mapped_acc = remap[acc]
            union_nfa.accepts.add(mapped_acc)
            label_of[mapped_acc] = token_cls.name

    return determinize(union_nfa, label_of, spec.names)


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


def _match_longest(dfa: DFA, text: str, start_pos: int) -> tuple[str, int]:
    """Walk `dfa` from `start_pos` and return (label, end_pos) of longest match."""
    curr = dfa.start
    best_label: str | None = None
    best_end = start_pos

    for cursor in range(start_pos, len(text)):
        curr = dfa.transitions.get(curr, {}).get(text[cursor])
        if curr is None:
            break
        if curr in dfa.accepts:
            best_label = dfa.accepts[curr]
            best_end = cursor + 1

    if best_label is None:
        raise ScanError(f"no token at position {start_pos}", start_pos)
    return best_label, best_end


def scan(dfa: DFA, spec: "TokenSpec", text: str) -> list[Token]:
    """Tokenize `text` by repeated maximal munch from the DFA start state."""
    ignored = _get_skip_classes(spec)
    emitted: list[Token] = []
    offset = 0

    while offset < len(text):
        tok_type, end_offset = _match_longest(dfa, text, offset)
        if tok_type not in ignored:
            emitted.append(Token(tok_type, text[offset:end_offset], offset))
        offset = end_offset

    return emitted