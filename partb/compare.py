"""Part B comparison script: minitok (DFA) vs. bpe_from_scratch vs. tiktoken.

Requires a user-provided >= 2 KB mixed code + prose file at `partb/corpus.txt`.
Evaluates:
  1. Vocabulary capacity and distinct emitted tokens/types (scannable lines)
  2. Token counts, scanner coverage, and chars/token compression (scannable lines)
  3. Rare words (freq <= 2 in full held-out split; like-for-like + OOV breakdown)
  4. Standalone numeric literals (INT and FLOAT in full held-out split)
  5. Emoji and multi-byte UTF-8 handling
"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import re
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import tiktoken

from minitok.automata import DFA, ScanError, Token, build_token_dfa, scan
from minitok.bpe_from_scratch import decode, encode, train_bpe
from minitok.spec import TokenSpec, load_spec

NUM_MERGES = 250
TRAIN_FRACTION = 0.56
CORPUS_PATH = Path(__file__).resolve().parent / "corpus.txt"
RESULTS_PATH = Path(__file__).resolve().parent / "results.txt"

SPEC_SKIP_WS = json.dumps({
    "tokens": [
        {"name": "WS", "regex": "( |\t|\n)*", "skip": True},
        {"name": "FLOAT", "regex": "<digit>*.<digit>*", "skip": False},
        {"name": "INT", "regex": "<digit>*", "skip": False},
        {"name": "IDENT", "regex": "<letter>|<letter>(<letter>|<digit>|_)*", "skip": False},
        {"name": "OP", "regex": "==|=|\\+|\\-|\\*|/|<|>", "skip": False},
    ]
})

SPEC_KEEP_WS = json.dumps({
    "tokens": [
        {"name": "WS", "regex": "( |\t|\n)*", "skip": False},
        {"name": "FLOAT", "regex": "<digit>*.<digit>*", "skip": False},
        {"name": "INT", "regex": "<digit>*", "skip": False},
        {"name": "IDENT", "regex": "<letter>|<letter>(<letter>|<digit>|_)*", "skip": False},
        {"name": "OP", "regex": "==|=|\\+|\\-|\\*|/|<|>", "skip": False},
    ]
})

EDGE_CASES = {
    "Whitespace-only (zero-div guard)": "   \t\n  ",
    "Colon OOV": "price: 19.99",
    "Currency symbol OOV": "$19.99",
    "Exclamation + Emoji OOV": "OK! 🚀",
}

EMOJI_SUITE = "🚀 🔥 ✅ 🧠 🐍 🎯"


def safe_ratio(numerator: int, denominator: int) -> float:
    """Return numerator / denominator safely without raising ZeroDivisionError."""
    return (numerator / denominator) if denominator > 0 else 0.0


def decode_tiktoken_piece(enc: tiktoken.Encoding, token_id: int) -> str:
    """Safely decode a single tiktoken ID without crashing on partial UTF-8 bytes."""
    raw_bytes = enc.decode_single_token_bytes(token_id)
    text = raw_bytes.decode("utf-8", errors="replace")
    return f"{text!r} ({list(raw_bytes)})"


def load_corpus(path: Path) -> tuple[str, int]:
    """Load the user's >= 2 KB UTF-8 corpus (stripping any BOM) and return (text, byte_len)."""
    if not path.exists():
        raise FileNotFoundError(
            f"Missing corpus file: {path}\n"
            "Create partb/corpus.txt in UTF-8 with at least 2 KB (2048 bytes) of your own mixed code and prose."
        )
    raw_bytes = path.read_bytes()
    byte_len = len(raw_bytes)
    if byte_len < 2048:
        raise ValueError(f"Corpus must be at least 2048 bytes (2 KB); got {byte_len} bytes.")
    corpus = path.read_text(encoding="utf-8-sig")
    return corpus, byte_len


def split_train_eval(corpus: str, train_fraction: float = TRAIN_FRACTION) -> tuple[str, str]:
    """Split corpus on a newline boundary into disjoint training and held-out splits."""
    approx_idx = int(len(corpus) * train_fraction)
    newline_idx = corpus.find("\n", approx_idx)
    split_idx = (newline_idx + 1) if newline_idx != -1 else approx_idx
    return corpus[:split_idx], corpus[split_idx:]


def scan_resilient(
    dfa: DFA, spec: TokenSpec, text: str
) -> tuple[list[Token], str, int, int, tuple[int, str] | None]:
    """Scan line-by-line and return (tokens, scannable_text, lines_ok, lines_err, first_error)."""
    tokens: list[Token] = []
    scannable_lines: list[str] = []
    lines_ok = 0
    lines_err = 0
    first_error: tuple[int, str] | None = None
    offset = 0

    for line in text.splitlines(keepends=True):
        try:
            line_tokens = scan(dfa, spec, line)
            tokens.extend(line_tokens)
            scannable_lines.append(line)
            lines_ok += 1
        except ScanError as err:
            lines_err += 1
            if first_error is None:
                abs_pos = offset + err.position
                first_error = (abs_pos, text[abs_pos])
        offset += len(line)

    return tokens, "".join(scannable_lines), lines_ok, lines_err, first_error


def main() -> None:
    corpus, total_bytes = load_corpus(CORPUS_PATH)
    train_text, eval_text = split_train_eval(corpus, TRAIN_FRACTION)

    spec_skip = load_spec(SPEC_SKIP_WS)
    dfa_skip = build_token_dfa(spec_skip)

    spec_keep = load_spec(SPEC_KEEP_WS)
    dfa_keep = build_token_dfa(spec_keep)

    # Train custom BPE exclusively on train_text with fixed NUM_MERGES
    merges = train_bpe(train_text, num_merges=NUM_MERGES)
    base_chars = set(train_text)
    bpe_vocab_capacity = len(base_chars) + len(merges)

    enc_cl100k = tiktoken.get_encoding("cl100k_base")
    enc_r50k = tiktoken.get_encoding("r50k_base")

    _, train_scannable, train_ok, train_err, _ = scan_resilient(dfa_skip, spec_skip, train_text)

    lines: list[str] = [
        "================================================================================",
        "PART B BENCHMARK: minitok (DFA) vs. bpe_from_scratch vs. tiktoken",
        "================================================================================",
        f"Corpus file          : {CORPUS_PATH.name} ({total_bytes} bytes total)",
        f"Train/eval split     : {TRAIN_FRACTION:.2f} / {1 - TRAIN_FRACTION:.2f} (newline-aligned)",
        f"Training split       : {len(train_text.encode('utf-8'))} bytes ({len(train_text)} chars; "
        f"{train_ok}/{train_ok + train_err} lines scannable, {safe_ratio(100 * len(train_scannable), len(train_text)):.1f}% chars)",
        f"Held-out eval split  : {len(eval_text.encode('utf-8'))} bytes ({len(eval_text)} chars)",
        f"minitok DFA states   : {len(dfa_skip.states)} unminimized ({len(dfa_skip.accepts)} accepting)",
        f"Custom BPE merges    : {len(merges)} (fixed NUM_MERGES={NUM_MERGES})",
        "",
    ]

    # 1 & 2. Scope: SCANNABLE HELD-OUT LINES ONLY (identical denominator for all tokenizers)
    eval_chars = len(eval_text)
    mt_skip_toks, scannable_text, skip_ok, skip_err, first_err = scan_resilient(
        dfa_skip, spec_skip, eval_text
    )
    mt_keep_toks, _, _, _, _ = scan_resilient(dfa_keep, spec_keep, eval_text)

    scannable_chars = len(scannable_text)
    bpe_scan_toks = encode(scannable_text, merges)
    assert decode(bpe_scan_toks) == scannable_text
    cl_scan_ids = enc_cl100k.encode(scannable_text)
    r50_scan_ids = enc_r50k.encode(scannable_text)

    skip_schema_size = sum(1 for r in spec_skip.tokens if not r.skip)
    keep_schema_size = len(spec_keep.tokens)
    mt_skip_active_types = len({t.type for t in mt_skip_toks})
    mt_keep_active_types = len({t.type for t in mt_keep_toks})
    mt_skip_unique_lexemes = len({t.lexeme for t in mt_skip_toks})

    lines.extend([
        f"--- 1 & 2. SCANNABLE HELD-OUT LINES ({scannable_chars} chars): VOCABULARY, TOKENS & COMPRESSION ---",
        f"{'Tokenizer':<22} | {'Vocab / Schema Size':<21} | {'Distinct Emitted':<22} | {'Tokens':<7} | {'Chars/Tok':<9}",
        "-" * 92,
        f"{'minitok (skip WS)':<22} | {f'{skip_schema_size} token types':<21} | {f'{mt_skip_active_types} types ({mt_skip_unique_lexemes} lex)':<22} | {len(mt_skip_toks):<7} | {safe_ratio(scannable_chars, len(mt_skip_toks)):<9.2f}",
        f"{'minitok (keep WS)':<22} | {f'{keep_schema_size} token types':<21} | {f'{mt_keep_active_types} types':<22} | {len(mt_keep_toks):<7} | {safe_ratio(scannable_chars, len(mt_keep_toks)):<9.2f}",
        f"{'bpe_from_scratch':<22} | {f'{bpe_vocab_capacity} ({len(base_chars)}+{len(merges)})':<21} | {f'{len(set(bpe_scan_toks))} subwords':<22} | {len(bpe_scan_toks):<7} | {safe_ratio(scannable_chars, len(bpe_scan_toks)):<9.2f}",
        f"{'tiktoken cl100k_base':<22} | {f'{enc_cl100k.n_vocab} subwords':<21} | {f'{len(set(cl_scan_ids))} token IDs':<22} | {len(cl_scan_ids):<7} | {safe_ratio(scannable_chars, len(cl_scan_ids)):<9.2f}",
        f"{'tiktoken r50k_base':<22} | {f'{enc_r50k.n_vocab} subwords':<21} | {f'{len(set(r50_scan_ids))} token IDs':<22} | {len(r50_scan_ids):<7} | {safe_ratio(scannable_chars, len(r50_scan_ids)):<9.2f}",
        "",
        f"  minitok line coverage: {skip_ok}/{skip_ok + skip_err} lines scanned "
        f"({safe_ratio(100 * scannable_chars, eval_chars):.1f}% of held-out chars; table covers only these {scannable_chars} scannable chars)"
        + (f"; first ScanError at pos {first_err[0]} ({first_err[1]!r})" if first_err else "; 0 ScanErrors"),
        "",
    ])

    # 3. Scope: FULL HELD-OUT SPLIT (reports both like-for-like accepted IDENTs and full-set with OOVs)
    word_occurrences = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", eval_text)
    word_counts = Counter(word_occurrences)
    rare_words = sorted([w for w, cnt in word_counts.items() if cnt <= 2])

    accepted_rare: list[str] = []
    mt_oov_words: list[str] = []
    mt_rare_scanned: list[list[Token]] = []
    for w in rare_words:
        try:
            mt_rare_scanned.append(scan(dfa_skip, spec_skip, w))
            accepted_rare.append(w)
        except ScanError:
            mt_oov_words.append(w)

    mt_rare_toks = sum(len(toks) for toks in mt_rare_scanned)
    mt_rare_types = sorted({t.type for toks in mt_rare_scanned for t in toks})
    assert all(len(toks) == 1 and toks[0].type == "IDENT" for toks in mt_rare_scanned)

    # Like-for-like totals on accepted_rare only
    bpe_acc_toks = sum(len(encode(w, merges)) for w in accepted_rare)
    cl_acc_toks = sum(len(enc_cl100k.encode(w)) for w in accepted_rare)
    r50_acc_toks = sum(len(enc_r50k.encode(w)) for w in accepted_rare)

    # Full-set totals across all rare_words (including leading-'_' words)
    bpe_all_toks = sum(len(encode(w, merges)) for w in rare_words)
    cl_all_toks = sum(len(enc_cl100k.encode(w)) for w in rare_words)
    r50_all_toks = sum(len(enc_r50k.encode(w)) for w in rare_words)

    sample_accepted = sorted(accepted_rare, key=lambda w: (-len(w), w))[:3]
    sample_oov = sorted(mt_oov_words, key=lambda w: (-len(w), w))[:2]
    sample_rare = sample_accepted + sample_oov

    lines.extend([
        f"--- 3. RARE WORDS ANALYSIS (FULL HELD-OUT SPLIT: {len(rare_words)} words with freq <= 2) ---",
        f"  [Like-for-like over {len(accepted_rare)} valid IDENT rare words (same denominator for all tokenizers)]",
        f"    minitok (DFA)        : {mt_rare_toks:3d} tokens | {safe_ratio(mt_rare_toks, len(accepted_rare)):.2f} toks/word (verified types: {mt_rare_types})",
        f"    bpe_from_scratch     : {bpe_acc_toks:3d} tokens | {safe_ratio(bpe_acc_toks, len(accepted_rare)):.2f} toks/word",
        f"    tiktoken cl100k_base : {cl_acc_toks:3d} tokens | {safe_ratio(cl_acc_toks, len(accepted_rare)):.2f} toks/word",
        f"    tiktoken r50k_base   : {r50_acc_toks:3d} tokens | {safe_ratio(r50_acc_toks, len(accepted_rare)):.2f} toks/word",
        f"  [Full rare-word set ({len(rare_words)} words, including {len(mt_oov_words)} leading-'_' OOV words)]",
        f"    minitok (DFA)        : {len(mt_oov_words)} of {len(rare_words)} rejected as OOV (leading '_'): {mt_oov_words[:5]}",
        f"    bpe_from_scratch     : {bpe_all_toks:3d} tokens | {safe_ratio(bpe_all_toks, len(rare_words)):.2f} toks/word",
        f"    tiktoken cl100k_base : {cl_all_toks:3d} tokens | {safe_ratio(cl_all_toks, len(rare_words)):.2f} toks/word",
        f"    tiktoken r50k_base   : {r50_all_toks:3d} tokens | {safe_ratio(r50_all_toks, len(rare_words)):.2f} toks/word",
        "  Sample rare-word segmentations:",
    ])
    for w in sample_rare:
        mt_repr = "ScanError (leading '_')" if w.startswith("_") else f"['{w}']"
        bpe_pieces = encode(w, merges)
        cl_pieces = [enc_cl100k.decode_single_token_bytes(t).decode("utf-8", errors="replace") for t in enc_cl100k.encode(w)]
        lines.append(f"    {w:<22} -> minitok: {mt_repr:<23} | BPE: {bpe_pieces} | cl100k: {cl_pieces}")
    lines.append("")

    # 4. Scope: FULL HELD-OUT SPLIT (excludes digits inside identifiers like UTF8 or alpha_1)
    number_occurrences = re.findall(r"(?<![A-Za-z_0-9])\d+(?:\.\d+)?(?![A-Za-z_0-9])", eval_text)
    mt_num_scanned = [scan(dfa_skip, spec_skip, num) for num in number_occurrences]
    mt_num_toks = sum(len(toks) for toks in mt_num_scanned)
    mt_num_types = sorted({t.type for toks in mt_num_scanned for t in toks})
    assert all(len(toks) == 1 and toks[0].type in {"INT", "FLOAT"} for toks in mt_num_scanned)

    bpe_num_toks = sum(len(encode(num, merges)) for num in number_occurrences)
    cl_num_toks = sum(len(enc_cl100k.encode(num)) for num in number_occurrences)
    r50_num_toks = sum(len(enc_r50k.encode(num)) for num in number_occurrences)

    distinct_nums = list(dict.fromkeys(number_occurrences))
    float_samples = [n for n in distinct_nums if "." in n][:2]
    int_samples = [n for n in distinct_nums if "." not in n][:2]
    sample_nums = (float_samples + int_samples) or distinct_nums[:4]

    lines.extend([
        f"--- 4. STANDALONE NUMBERS ANALYSIS (FULL HELD-OUT SPLIT: {len(number_occurrences)} INT/FLOAT literals) ---",
        f"  minitok (DFA)        : {mt_num_toks:3d} total tokens | {safe_ratio(mt_num_toks, len(number_occurrences)):.2f} toks/number (verified types: {mt_num_types})",
        f"  bpe_from_scratch     : {bpe_num_toks:3d} total tokens | {safe_ratio(bpe_num_toks, len(number_occurrences)):.2f} toks/number",
        f"  tiktoken cl100k_base : {cl_num_toks:3d} total tokens | {safe_ratio(cl_num_toks, len(number_occurrences)):.2f} toks/number",
        f"  tiktoken r50k_base   : {r50_num_toks:3d} total tokens | {safe_ratio(r50_num_toks, len(number_occurrences)):.2f} toks/number",
        "  Sample numeric splits:",
    ])
    for num in sample_nums:
        mt_p = [(t.type, t.lexeme) for t in scan(dfa_skip, spec_skip, num)]
        bpe_p = encode(num, merges)
        cl_p = [enc_cl100k.decode_single_token_bytes(t).decode("utf-8", errors="replace") for t in enc_cl100k.encode(num)]
        lines.append(f"    {num:<12} -> minitok: {mt_p} | BPE: {bpe_p} | cl100k: {cl_p}")
    lines.append("")

    # 5. Emoji & Multi-Byte UTF-8 Analysis
    emojis = EMOJI_SUITE.split()
    lines.append(f"--- 5. EMOJI & MULTI-BYTE UTF-8 ANALYSIS ({len(emojis)} emojis) ---")
    for em in emojis:
        try:
            scan(dfa_skip, spec_skip, em)
            mt_status = "ACCEPTED"
        except ScanError as err:
            mt_status = f"ScanError at pos {err.position}"
        bpe_em = encode(em, merges)
        cl_em_ids = enc_cl100k.encode(em)
        r50_em_ids = enc_r50k.encode(em)
        cl_em_bytes = [decode_tiktoken_piece(enc_cl100k, tid) for tid in cl_em_ids]
        lines.append(
            f"  {em} (UTF-8 {len(em.encode('utf-8'))}B) -> minitok: {mt_status} | "
            f"BPE: {len(bpe_em)} tok {bpe_em} | cl100k: {len(cl_em_ids)} toks {cl_em_bytes} | r50k: {len(r50_em_ids)} toks"
        )
    lines.append("")

    # 6. Isolated OOV & Whitespace-Only Edge Cases
    lines.append("--- 6. ISOLATED OOV & EDGE-CASE PROBES ---")
    for label, sample in EDGE_CASES.items():
        try:
            toks = scan(dfa_skip, spec_skip, sample)
            mt_res = f"{len(toks)} tokens ({safe_ratio(len(sample), len(toks)):.2f} chars/tok)"
        except ScanError as err:
            mt_res = f"ScanError at pos {err.position} ({sample[err.position]!r})"
        cl_ids = enc_cl100k.encode(sample)
        lines.append(f"  {label:<32} ({sample!r}): minitok -> {mt_res} | cl100k -> {len(cl_ids)} tokens")

    output = "\n".join(lines)
    RESULTS_PATH.write_text(output, encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()