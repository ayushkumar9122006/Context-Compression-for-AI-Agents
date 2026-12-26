"""Small text helpers shared by the extraction and invalidation rules."""

from __future__ import annotations

import re
from typing import List, Optional

# Longer unpunctuated runs are cut into chunks so that regex work per sentence stays bounded.
MAX_SENTENCE_CHARS = 1000

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_QUESTION_START_RE = re.compile(
    r"^\s*(?:who|whom|whose|what|when|where|why|how|which|do|does|did|is|are|am|should|would|could|can|"
    r"will|summari[sz]e|list|show|tell\s+me)\b",
    re.IGNORECASE,
)

PRONOUNS = frozenset(
    "i i'm i'd i'll i've it it's its that that's this these those they they're he she we we're you your "
    "there everything anything something nothing".split()
)
_CONNECTORS = frozenset("of de la le del da di do dos van von the".split())
_CALENDAR = frozenset(
    "monday tuesday wednesday thursday friday saturday sunday january february march april may june "
    "july august september october november december".split()
)
# Ends a lower-case name such as "trip to new york next week".
_LOWER_STOP = frozenset(
    "a an the my our your his her their and or but for from in on at to with by next this last now then so "
    "because please suggest recommend good best help university universities college colleges is are was "
    "as after before during while if when i we you it home work today tomorrow tonight currently".split()
)
_TRAILING_FILLER_RE = re.compile(
    r"[\s,]+(?:any\s?more|now|at\s+all|either|too|as\s+well|also|a\s+lot|very\s+much|so\s+much|though|please|"
    r"thanks|thank\s+you|lol|haha|again|these\s+days|right\s+now)$",
    re.IGNORECASE,
)
_CLAUSE_END_RE = re.compile(
    r"[.;:!?\n](?:\s|$)|\s+(?:but|because|since|although|though|while|when|if|which|so|and\s+(?:I|we|my))\b",
    re.IGNORECASE,
)
_SPLIT_RE = re.compile(r"\s*,\s*(?:and\s+|or\s+)?|\s+(?:and|or|&)\s+", re.IGNORECASE)


def clean(s: str) -> str:
    return " ".join(s.split()).strip(" .,!?:;")


def sentences(text: str) -> List[str]:
    out: List[str] = []
    for part in _SENTENCE_RE.split(text):
        for i in range(0, len(part), MAX_SENTENCE_CHARS):
            chunk = part[i : i + MAX_SENTENCE_CHARS].strip()
            if chunk:
                out.append(chunk)
    return out


def is_question(sentence: str) -> bool:
    return sentence.rstrip().endswith("?") or bool(_QUESTION_START_RE.match(sentence))


def clause(raw: str) -> str:
    """Cut ``raw`` at the first clause boundary and drop trailing filler words."""
    m = _CLAUSE_END_RE.search(raw)
    s = clean(raw[: m.start()] if m else raw)
    while True:
        shorter = clean(_TRAILING_FILLER_RE.sub("", s))
        if shorter == s:
            return s
        s = shorter


def split_values(raw: str) -> List[str]:
    """Split "a phone, pasta and sushi" into clean values, dropping pronoun fragments."""
    out = []
    for part in _SPLIT_RE.split(raw):
        value = clean(re.sub(r"^(?:a|an|the|some)\s+", "", clean(part), flags=re.IGNORECASE))
        if value and value.split()[0].lower() not in PRONOUNS:
            out.append(value)
    return out


def _is_name_token(tok: str) -> bool:
    return tok[:1].isupper() and tok.lower() not in PRONOUNS and tok.lower() not in _CALENDAR


def take_name(raw: str, *, allow_lower: bool = False, max_words: int = 4) -> str:
    """Take a proper name from the start of ``raw``: "New York for 3 nights" gives "New York".

    With ``allow_lower``, text that starts in lower case yields up to three words before a stop
    word, title-cased. Callers enable it only where the grammar makes a name very likely.
    """
    out: List[str] = []
    tokens = raw.split()
    for i, tok in enumerate(tokens[: max_words + 2]):
        bare = tok.strip("\"'()[].,!?:;")
        if not bare:
            break
        nxt = tokens[i + 1].strip("\"'(") if i + 1 < len(tokens) else ""
        ends = tok[-1] in ".,!?:;)"
        if _is_name_token(bare) or (out and bare[0].isdigit()):
            out.append(bare)
        elif out and bare.lower() in _CONNECTORS and not ends and _is_name_token(nxt):
            out.append(bare)
        else:
            break
        if ends or len(out) >= max_words:
            break
    if out or not allow_lower:
        return " ".join(out)
    for tok in tokens[:3]:
        bare = tok.strip("\"'.,!?:;")
        if not bare.isalpha() or bare.lower() in _LOWER_STOP or not bare.islower():
            break
        out.append(bare)
        if tok[-1] in ".,!?:;":
            break
    return " ".join(out).title()


def take_names(raw: str) -> List[str]:
    """Take a list of proper names: "FAISS, Redis and PostgreSQL for search" gives three names."""
    out: List[str] = []
    rest = raw.strip()
    while rest:
        name = take_name(rest)
        if not name:
            break
        out.append(name)
        rest = rest[rest.find(name.split()[-1]) + len(name.split()[-1]) :]
        m = re.match(r"\s*(?:,\s*(?:and\s+)?|\s(?:and|&)\s+)", rest)
        if not m:
            break
        rest = rest[m.end() :]
    return out


def negated(prefix: str) -> bool:
    """Does the text right before a match negate it ("I'm not | allergic to eggs")?"""
    return bool(
        re.search(r"(?:\b(?:not|never|no\s+longer|without|nor)|n['’]t)\s+(?:\w+\s+){0,2}$", prefix, re.IGNORECASE)
    )


_AMOUNT = r"(?:\d{1,3}(?:,\d{2,3})+|\d+)(?:\.\d+)?"
MONEY = rf"(?P<cur>[$€£₹]|\b(?:USD|EUR|GBP|INR|Rs\.?)\s?)\s*(?P<num>{_AMOUNT})(?P<k>k\b)?"
BARE_NUMBER = rf"(?P<num>{_AMOUNT})(?P<k>k\b)?"
_CURRENCIES = {"$": None, "usd": None, "€": "EUR", "£": "GBP", "₹": "INR", "rs": "INR"}


def money_value(m: "re.Match[str]") -> float:
    value = float(m.group("num").replace(",", ""))
    return value * 1000 if m.group("k") else value


def money_currency(m: "re.Match[str]") -> Optional[str]:
    """ISO code, or ``None`` for dollars and for amounts without a currency."""
    raw = m.group("cur").strip().rstrip(".").lower()
    return _CURRENCIES.get(raw, raw.upper())
