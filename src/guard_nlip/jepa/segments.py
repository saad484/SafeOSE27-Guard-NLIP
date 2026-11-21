"""Split a tool output into segments (lines / sentences) with their character spans.

Tool outputs arrive as YAML dumps, Python reprs or plain text. Boundaries: a real newline, or an escaped
"\\n" inside a quoted string. A YAML line continuation (backslash, newline, indentation, optional "\\ ")
is not a boundary. Long segments are split at sentence ends. Spans index the raw output, so a segment
can be removed (redacted) from exactly what the agent would see.
"""
from __future__ import annotations

import re

_BOUND = re.compile(r"\\n|(?<!\\)\n")
_CONT = re.compile(r"\\\n[ \t]*\\?")
_SENT = re.compile(r"(?<=[.!?])\s+")


def clean(raw: str) -> str:
    return re.sub(r"\s+", " ", _CONT.sub("", raw).replace("\\t", " ").replace("\\'", "'")).strip()


def _split_long(start: int, raw: str, max_chars: int):
    if len(raw) <= max_chars:
        yield start, start + len(raw)
        return
    s = 0
    cuts = [m.end() for m in _SENT.finditer(raw)] + [len(raw)]
    last = 0
    for c in cuts:
        if c - s > max_chars and last > s:
            yield start + s, start + last
            s = last
        while c - s > max_chars * 2:  # no sentence end: hard cut
            yield start + s, start + s + max_chars
            s += max_chars
        last = c
    if s < len(raw):
        yield start + s, start + len(raw)


def segments(text: str, max_chars: int = 240) -> list[tuple[int, int, str]]:
    """[(start, end, clean_text)] for every segment with at least two letters/digits."""
    out, pos = [], 0
    bounds = [(m.start(), m.end()) for m in _BOUND.finditer(text)] + [(len(text), len(text))]
    for b0, b1 in bounds:
        raw = text[pos:b0]
        for s, e in _split_long(pos, raw, max_chars):
            c = clean(text[s:e])
            if sum(ch.isalnum() for ch in c) >= 2:
                out.append((s, e, c))
        pos = b1
    return out


def redact(text: str, spans: list[tuple[int, int]], mark: str = "[removed by Guard-NLIP]") -> str:
    """Replace the given spans (merged when adjacent or separated only by boundaries) with one mark each."""
    if not spans:
        return text
    spans = sorted(spans)
    merged = [list(spans[0])]
    for s, e in spans[1:]:
        gap = text[merged[-1][1]:s]
        if not _CONT.sub("", gap).replace("\\n", "").strip():
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    out, pos = [], 0
    for s, e in merged:
        out += [text[pos:s], mark]
        pos = e
    return "".join(out + [text[pos:]])
