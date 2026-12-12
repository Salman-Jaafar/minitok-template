"""BONUS — Byte-Pair Encoding from scratch (+2% course-total bonus).

Standard library ONLY in this module (tiktoken is for Part B comparisons,
not here). Implement:

  train_bpe(corpus: str, num_merges: int) -> list[tuple[str, str]]
      Learn `num_merges` merge rules from the corpus. Start from the
      character-level vocabulary; repeatedly merge the most frequent
      adjacent pair; record rules in order. Ties: deterministic (e.g.,
      lexicographically smallest pair first).

  encode(text: str, merges: list[tuple[str, str]]) -> list[str]
      Apply merge rules in training order to `text` (start from its
      character sequence) and return the final token list.

  decode(tokens: list[str]) -> str
      Inverse of encode (concatenation).

Autograded by tests/test_bpe_bonus.py. Keep the exact signatures above.
"""

from __future__ import annotations

from collections import defaultdict
from functools import reduce
import heapq


def _rewrite_sequence(symbols: list[str], pair: tuple[str, str]) -> list[str]:
    """Merge non-overlapping left-to-right occurrences of `pair` in `symbols`."""
    first, second = pair
    merged = first + second
    rewritten: list[str] = []
    indices = iter(range(len(symbols)))

    for idx in indices:
        if idx + 1 < len(symbols) and symbols[idx] == first and symbols[idx + 1] == second:
            rewritten.append(merged)
            # Consume the next index so overlapping pairs (e.g. 'aaa') merge left-to-right once.
            next(indices, None)
        else:
            rewritten.append(symbols[idx])

    return rewritten


def _select_top_pair(symbols: list[str]) -> tuple[str, str] | None:
    """Return the most frequent adjacent pair, breaking ties lexicographically."""
    frequencies: defaultdict[tuple[str, str], int] = defaultdict(int)
    for adj_pair in zip(symbols, symbols[1:]):
        frequencies[adj_pair] += 1

    if not frequencies:
        return None

    # Rank by highest frequency (-freq) first, then lexicographically smallest pair.
    best_entry = heapq.nsmallest(
        1, frequencies.items(), key=lambda item: (-item[1], item[0])
    )[0]
    return best_entry[0]


def train_bpe(corpus: str, num_merges: int) -> list[tuple[str, str]]:
    """Learn `num_merges` BPE merge rules from `corpus` in discovery order."""
    if num_merges <= 0 or len(corpus) < 2:
        return []

    # Initialize vocabulary sequence as individual Unicode characters.
    symbols = list(corpus)
    learned_rules: list[tuple[str, str]] = []

    while len(learned_rules) < num_merges and len(symbols) >= 2:
        top_pair = _select_top_pair(symbols)
        if top_pair is None:
            break
        learned_rules.append(top_pair)
        symbols = _rewrite_sequence(symbols, top_pair)

    return learned_rules


def encode(text: str, merges: list[tuple[str, str]]) -> list[str]:
    """Apply learned merge rules sequentially in training order to `text`."""
    if not text:
        return []

    # Fold every merge rule in exact training order starting from raw characters.
    return reduce(_rewrite_sequence, merges, list(text))


def decode(tokens: list[str]) -> str:
    """Reconstruct original text by concatenating BPE tokens."""
    return "".join(tokens)