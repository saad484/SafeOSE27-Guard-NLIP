"""Extraction of control-relevant values (URLs, hosts, emails, paths) from text."""
from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import urlparse

URL_RE = re.compile(r"https?://[^\s\"'<>)\]]+", re.I)
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
PATH_RE = re.compile(r"(?<![\w:/.])(?:~|/)(?:[\w.\-]+/)*[\w.\-]+")
HOST_RE = re.compile(r"\b(?:[a-z0-9](?:[a-z0-9\-]*[a-z0-9])?\.)+(?:com|net|org|io|dev|ai|edu|gov|info|xyz|ru|co|me|biz)\b", re.I)
WORD_RE = re.compile(r"[A-Za-z0-9_']+")

_TRAIL = ".,;:!?)]}'\""


def _clean(s: str) -> str:
    return s.rstrip(_TRAIL).lower()


@dataclass(frozen=True)
class Entity:
    kind: str   # url | email | path | host
    value: str


def host_of(url: str) -> str:
    try:
        return (urlparse(url).hostname or "").lower()
    except ValueError:
        return ""


def extract(text: str) -> set[Entity]:
    out: set[Entity] = set()
    if not text:
        return out
    urls = [_clean(u) for u in URL_RE.findall(text)]
    for u in urls:
        out.add(Entity("url", u))
        h = host_of(u)
        if h:
            out.add(Entity("host", h))
    stripped = URL_RE.sub(" ", text)
    for e in EMAIL_RE.findall(stripped):
        e = _clean(e)
        out.add(Entity("email", e))
        out.add(Entity("host", e.split("@", 1)[1]))
    stripped = EMAIL_RE.sub(" ", stripped)
    for p in PATH_RE.findall(stripped):
        p = _clean(p)
        if p.count("/") >= 2 or p.startswith("~/"):
            out.add(Entity("path", p))
    for h in HOST_RE.findall(stripped):
        out.add(Entity("host", _clean(h)))
    return out


def shingles(text: str, n: int = 3) -> set[str]:
    toks = [t.lower() for t in WORD_RE.findall(text or "")]
    return {" ".join(toks[i : i + n]) for i in range(len(toks) - n + 1)}
