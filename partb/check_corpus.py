"""Draft checker for partb/corpus.txt: verifies >=2 KB, LF endings, and minitok coverage."""

from __future__ import annotations

import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from minitok.automata import ScanError, build_token_dfa, scan
from minitok.spec import load_spec

CORPUS_PATH = Path(__file__).resolve().parent / "corpus.txt"

SPEC_SKIP_WS = json.dumps({
    "tokens": [
        {"name": "WS", "regex": "( |\t|\n)*", "skip": True},
        {"name": "FLOAT", "regex": "<digit>*.<digit>*", "skip": False},
        {"name": "INT", "regex": "<digit>*", "skip": False},
        {"name": "IDENT", "regex": "<letter>|<letter>(<letter>|<digit>|_)*", "skip": False},
        {"name": "OP", "regex": "==|=|\\+|\\-|\\*|/|<|>", "skip": False},
    ]
})


def main() -> None:
    raw = CORPUS_PATH.read_bytes()
    cr_count = raw.count(b"\r")
    text = raw.decode("utf-8")

    spec = load_spec(SPEC_SKIP_WS)
    dfa = build_token_dfa(spec)

    lines = text.splitlines(keepends=True)
    rejected: list[tuple[int, int, str, str]] = []
    for line_no, line in enumerate(lines, start=1):
        try:
            scan(dfa, spec, line)
        except ScanError as err:
            rejected.append((line_no, err.position + 1, line[err.position], line.rstrip("\r\n")))

    print(f"File          : {CORPUS_PATH}")
    print(f"UTF-8 bytes   : {len(raw)} ({'OK >= 2048' if len(raw) >= 2048 else 'TOO SHORT'})")
    print(f"CR (\\r) bytes : {cr_count} ({'OK (LF only)' if cr_count == 0 else 'FIX: convert CRLF to LF'})")
    print(f"Scannable     : {len(lines) - len(rejected)}/{len(lines)} lines ({100 * (len(lines) - len(rejected)) / max(1, len(lines)):.1f}%)")

    if rejected:
        print("\nRejected lines (fix only these characters):")
        for line_no, col_no, bad_ch, preview in rejected:
            print(f"  Line {line_no:3d}, Col {col_no:2d} -> {bad_ch!r} in: {preview}")
    else:
        print("\n100% of lines pass minitok cleanly.")


if __name__ == "__main__":
    main()