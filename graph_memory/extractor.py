"""Deterministic, regex-based entity and relationship extraction.

Rules run sentence by sentence. Each one stores only what its sentence states, so precision is
favoured over recall: phrasing that no rule covers is not remembered. The optional LLM extractor
in ``context_extractor_gemini`` adds recall on top of these rules.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any, Callable, Collection, List, Match, Optional

from .graph import STATUS_ACTIVE, STATUS_HISTORICAL, STATUS_SUPERSEDED, KnowledgeGraph, Node
from .invalidation import check_invalidation
from .policy import assert_value, relate, reversed_comparison, set_aversion, set_preference
from .textutil import (
    BARE_NUMBER,
    MONEY,
    PRONOUNS,
    clause,
    clean,
    is_question,
    money_currency,
    money_value,
    negated,
    sentences,
    split_values,
    take_name,
    take_names,
)

__all__ = ["EntityRule", "build_rules", "check_invalidation", "extract_entities"]

logger = logging.getLogger(__name__)

Handler = Callable[[Match[str], KnowledgeGraph, str], Any]


@dataclass(frozen=True)
class EntityRule:
    """A pattern and the handler that turns a match into graph updates."""

    type: str
    pattern: "re.Pattern[str]"
    handler: Handler
    # Most statements inside questions are not facts ("Do I like tea?"), but some requests carry
    # facts worth keeping ("Can you plan a trip to Paris?").
    in_questions: bool = False


I_AM = r"\bI(?:['’]?m|\s+am)"
_ADV = r"(?:(?:really|also|just|now|currently|always|still|actually|absolutely)\s+)?"
_RELATIONS = (
    r"brother|sister|friend|wife|husband|partner|girlfriend|boyfriend|colleague|coworker|manager|boss|"
    r"mother|father|mom|dad|son|daughter|cousin|roommate|mentor"
)
_DIETS = r"vegan|vegetarian|pescatarian|gluten[- ]free|diabetic"
_JOBS = (
    r"engineer|developer|programmer|designer|teacher|nurse|doctor|analyst|scientist|manager|writer|"
    r"consultant|researcher|lawyer|accountant|artist|chef|architect"
)
_MONTH = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|Sept?(?:ember)?|"
    r"Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
)
_WEEKDAY = r"(?:Mon|Tues|Wednes|Thurs|Fri|Satur|Sun)day"
_DATE = (
    rf"(?:{_MONTH}\s+\d{{1,2}}(?:st|nd|rd|th)?(?:,?\s+\d{{4}})?"
    rf"|\d{{1,2}}(?:st|nd|rd|th)?\s+(?:of\s+)?{_MONTH}(?:\s+\d{{4}})?"
    rf"|\d{{4}}-\d{{2}}-\d{{2}}|{_WEEKDAY})"
)

_NOT_A_PERSON = PRONOUNS | frozenset(
    "who what which everyone everybody nobody someone somebody anyone people user my the a an one and "
    "is was has said says will would also or".split()
)
_PREFERENCE_CATEGORIES = {
    "hobby": {"football", "cricket", "basketball", "chess"},
    "food": {"pasta", "sushi", "pizza", "coffee", "tea", "green tea", "ice cream", "icecream"},
    "place": {"mountains", "beaches", "beach"},
}


# ---- people ----
def _user(graph: KnowledgeGraph) -> Node:
    return graph.upsert("person", "user", data={"kind": "person"})


def _person(graph: KnowledgeGraph, name: str, relation: Optional[str] = None, **attrs: Any) -> Optional[Node]:
    name = clean(name)
    if not name or name.lower() in _NOT_A_PERSON:
        return None
    node = graph.upsert("person", name, data=attrs or None)
    if relation:
        relate(graph, _user(graph), relation.lower(), node)
    return node


def _known_person(graph: KnowledgeGraph, name: str) -> bool:
    return graph.find_by_type_name("person", name) is not None


def _handle_relative(m: Match[str], graph: KnowledgeGraph, text: str) -> None:
    name, rest = m.group(2), m.group(3) or ""
    # "my friend said": a lower-case word counts as a name only before a typical predicate.
    if not name[0].isupper() and not re.match(r"\s+(?:is|works|likes|loves|prefers)\b", rest):
        return
    node = _person(graph, name if name[0].isupper() else name.title(), m.group(1))
    job = re.match(
        r"\s+(?:is\s+working\s+in|works\s+in|works\s+as\s+an?|is\s+an?)\s+([A-Za-z][A-Za-z -]{2,40})", rest
    )
    if node and job:
        node.data["occupation"] = clean(re.split(r"\s+(?:and|at|for|in)\s+", job.group(1))[0]).lower()


def _handle_person_likes(m: Match[str], graph: KnowledgeGraph, text: str) -> None:
    owner = m.group(1)
    if owner.lower() in _NOT_A_PERSON or not (owner[0].isupper() or _known_person(graph, owner)):
        return
    node = _person(graph, owner)
    if node:
        for value in split_values(clause(m.group(2))):
            set_preference(graph, _category(value), value, owner=node.name)


def _handle_person_employer(m: Match[str], graph: KnowledgeGraph, text: str) -> None:
    org = take_name(m.group(2))
    if org and m.group(1).lower() not in _NOT_A_PERSON:
        node = _person(graph, m.group(1))
        if node:
            relate(graph, node, "works_at", graph.upsert("organization", org))


def _health_subject(prefix: str, graph: KnowledgeGraph) -> Optional[str]:
    """Who a health statement is about: ``None`` for the user, else a name or relation."""
    found = None
    pattern = rf"\bI\b|\b[Mm]y\s+({_RELATIONS})\b(?:\s+([A-Z]\w+))?|\b([A-Z][a-z]+)\s+(?:is|has|can)\b"
    for m in re.finditer(pattern, prefix):
        found = m
    if found is None or found.group() == "I":
        return None
    relation, named, bare = found.groups()
    name = named or bare or relation
    if name.lower() in _NOT_A_PERSON:
        return None
    node = _person(graph, name, relation)
    return node.name if node else None


# ---- health ----
def _health(graph: KnowledgeGraph, kind: str, values: Collection[str], owner: Optional[str], **attrs: Any) -> None:
    for value in values:
        assert_value(graph, "constraint", kind, value, owner=owner, **attrs)


def _handle_allergy(m: Match[str], graph: KnowledgeGraph, text: str) -> None:
    prefix = m.string[: m.start()]
    if not negated(prefix):
        _health(graph, "allergy", split_values(clause(m.group(1))), _health_subject(prefix, graph))


def _handle_cannot_eat(m: Match[str], graph: KnowledgeGraph, text: str) -> None:
    values = [
        v
        for v in split_values(clause(m.group(1)))
        if v.split()[0].lower() not in {"out", "another", "any", "much", "more", "anymore", "now", "yet"}
    ]
    owner = _health_subject(m.string[: m.start()] + " can", graph)
    _health(graph, "dietary_avoid", values, owner)


def _handle_intolerance(m: Match[str], graph: KnowledgeGraph, text: str) -> None:
    prefix = m.string[: m.start()]
    if negated(prefix):
        return
    owner = _health_subject(prefix, graph)
    what = m.group(1).lower()
    attrs = {}
    if re.search(r"\b(?:think|might|maybe|probably|suspect|possibly)\b", prefix, re.IGNORECASE):
        attrs["certainty"] = "unconfirmed"
    _health(graph, "intolerance", [f"{what} intolerance"], owner, **attrs)
    if what == "lactose":  # true by definition, not an inference about the user
        _health(graph, "dietary_avoid", ["dairy"], owner, derived_from="lactose intolerance", **attrs)


# ---- preferences ----
def _category(value: str) -> str:
    v = value.strip().lower()
    return next((c for c, words in _PREFERENCE_CATEGORIES.items() if v in words), "general")


def _prefer(graph: KnowledgeGraph, value: str, **kwargs: Any) -> None:
    value = re.sub(r"^to\s+", "", value)
    if 1 < len(value) <= 60:
        set_preference(graph, _category(value), value, **kwargs)


def _handle_like(m: Match[str], graph: KnowledgeGraph, text: str) -> None:
    raw = clause(m.group(1))
    than = r"over|more\s+than|rather\s+than|instead\s+of"
    prefers = re.search(r"\bI\s+(?:\w+\s+)?prefer\s", m.group(), re.IGNORECASE) is not None
    if prefers and not raw.lower().startswith("to "):
        than += "|to"  # "I prefer tea to coffee", but not "I prefer to walk to work"
    versus = re.match(rf"(.+?)\s+(?:{than})\s+(.+)$", raw, re.IGNORECASE)
    if versus:
        for value in split_values(versus.group(1)):
            _prefer(graph, value, priority="high", over=clean(versus.group(2)).lower())
        return
    for value in split_values(raw):
        # "I prefer coffee" after "I prefer tea over coffee" reverses the comparison.
        over = reversed_comparison(graph, value) if prefers else None
        _prefer(graph, value, priority="high" if over else "low", over=over)


def _handle_dislike(m: Match[str], graph: KnowledgeGraph, text: str) -> None:
    for value in split_values(clause(m.group(1))):
        if re.fullmatch(r"cold(?:\s+(?:weather|places|climates?))?", value, re.IGNORECASE):
            assert_value(graph, "constraint", "weather_preference", "avoid_cold")
        elif 1 < len(value) <= 60:
            set_aversion(graph, value.lower())


def _handle_interest(m: Match[str], graph: KnowledgeGraph, text: str) -> None:
    for value in split_values(clause(m.group(1))):
        set_preference(graph, "interest", value, priority="high")


# ---- the user's profile ----
def _handle_name(m: Match[str], graph: KnowledgeGraph, text: str) -> None:
    name = m.group(1) if m.group(1)[0].isupper() else m.group(1).title()
    assert_value(graph, "fact", "name", name)
    _user(graph).data["display_name"] = name


def _handle_employer(m: Match[str], graph: KnowledgeGraph, text: str, *, status: str = STATUS_ACTIVE) -> None:
    org = take_name(m.group(1), allow_lower=text.islower())
    if org:
        relate(graph, _user(graph), "works_at", graph.upsert("organization", org), status=status)
    role = re.search(r"\bas\s+an?\s+([a-z][a-z /-]{2,40}?)(?=\s+(?:and|in|at|for)\b|[.,;!?]|$)", m.group(1))
    if role and status == STATUS_ACTIVE:
        assert_value(graph, "profile", "job_title", role.group(1))


def _handle_identity(m: Match[str], graph: KnowledgeGraph, text: str) -> None:
    value = clean(m.group(1)).lower()
    org = take_name(m.group(2) or "")
    if org:
        relate(graph, _user(graph), "works_at", graph.upsert("organization", org))
    assert_value(graph, "profile", "role" if value.endswith("student") else "job_title", value)


def _handle_location(m: Match[str], graph: KnowledgeGraph, text: str, *, status: str = STATUS_ACTIVE) -> None:
    place = take_name(m.group(1), allow_lower=text.islower())
    if not place:
        return
    assert_value(graph, "fact", "location", place, status=status)
    if status != STATUS_ACTIVE:
        return
    node = graph.upsert("place", place, status=STATUS_ACTIVE, data={"role": "current"})
    for other in graph.query("place", status=STATUS_ACTIVE):
        if other.id != node.id and other.data.get("role") == "current":
            graph.set_status(other, STATUS_SUPERSEDED, superseded_by=node)


def _handle_study_abroad(m: Match[str], graph: KnowledgeGraph, text: str) -> None:
    assert_value(graph, "fact", "goal", "study abroad")
    place = take_name(m.group(1) or "", allow_lower=True)
    if place:
        assert_value(graph, "fact", "target_place", place)
        graph.upsert("place", place, data={"role": "target"})


def _fact(kind: str) -> Handler:
    def handler(m: Match[str], graph: KnowledgeGraph, text: str) -> None:
        value = clause(m.group(1))
        if len(value) <= 80:
            assert_value(graph, "fact", kind, value.lower())

    return handler


def _facts(kind: str) -> Handler:
    def handler(m: Match[str], graph: KnowledgeGraph, text: str) -> None:
        for value in split_values(clause(m.group(1))):
            value = re.sub(r"^(?:small|simple|little)\s+", "", value)
            assert_value(graph, "fact", kind, re.sub(r"\s+project$", "", value).lower())

    return handler


def _constraint(kind: str, value: Optional[str] = None) -> Handler:
    return lambda m, g, t: assert_value(g, "constraint", kind, value or m.group(1))


def _handle_deadline(m: Match[str], graph: KnowledgeGraph, text: str) -> None:
    assert_value(graph, "fact", "deadline", m.group(2), subject=clean(m.group(1)).lower())


# ---- projects and tools ----
def _handle_project_uses(m: Match[str], graph: KnowledgeGraph, text: str) -> None:
    explicit, name = m.group(1), m.group(2)
    if not explicit and graph.find_by_type_name("project", name) is None:
        return
    project = graph.upsert("project", name)
    for tool in take_names(m.group(3)):
        relate(graph, project, "uses", graph.upsert("technology", tool))


def _handle_user_uses(m: Match[str], graph: KnowledgeGraph, text: str) -> None:
    for tool in take_names(m.group(1)):
        relate(graph, _user(graph), "uses", graph.upsert("technology", tool))


# ---- items ----
def _item(graph: KnowledgeGraph, name: str, *, status: Optional[str] = None, prop: Optional[str] = None) -> Node:
    node = graph.upsert("item", clean(name).lower())
    if status:
        node.data["status"] = status
    if prop:
        props = node.data.setdefault("properties", [])
        if prop not in props:
            props.append(prop)
    return node


def _handle_bought(m: Match[str], graph: KnowledgeGraph, text: str) -> None:
    raw = re.split(rf"\s+(?:for|from|at|on)\s+|\s*{MONEY}", clause(m.group(1)))[0]
    when = re.search(r"\s+(last\s+\w+|yesterday|today)$", raw)
    if when:
        raw = raw[: when.start()]
        assert_value(graph, "fact", "purchase_time", when.group(1).lower())
    for value in split_values(raw):
        if len(value.split()) <= 4:
            _item(graph, value, status="owned")


def _known_item(graph: KnowledgeGraph, name: str) -> bool:
    return name.lower() in {"phone", "laptop"} or graph.find_by_type_name("item", name) is not None


def _handle_item_property(m: Match[str], graph: KnowledgeGraph, text: str) -> None:
    name, prop = m.group(1), m.group(2).lower()
    if not _known_item(graph, name) or prop in {"a", "an", "the", "not", "in", "on", "at", "my", "so", "very"}:
        return
    if prop == "broken":
        _item(graph, name, status="broken")
    else:
        _item(graph, name, prop=prop)


def _handle_item_status(status: str) -> Handler:
    def handler(m: Match[str], graph: KnowledgeGraph, text: str) -> None:
        if _known_item(graph, m.group(1)):
            _item(graph, m.group(1), status=status)
            if status == "returning":
                assert_value(graph, "fact", "return_plan", m.group(1).lower(), certainty="unconfirmed")

    return handler


def _handle_support_contact(m: Match[str], graph: KnowledgeGraph, text: str) -> None:
    """Resolve "it" to the only broken item, or to the item mentioned most recently."""
    items = graph.query("item")
    broken = [i for i in items if i.data.get("status") == "broken"]
    pool = broken if len(broken) == 1 else items
    target = max(pool, key=lambda n: n.updated_seq).name if pool else "unknown"
    assert_value(graph, "fact", "support_contact", target)


# ---- travel ----
def _city(graph: KnowledgeGraph, name: str, **data: Any) -> None:
    """A positive mention (re)activates a city, even one that was rejected earlier."""
    if name:
        graph.upsert("city", name, status=STATUS_ACTIVE, data=data or None)


def _handle_destination(m: Match[str], graph: KnowledgeGraph, text: str) -> None:
    if negated(m.string[: m.start()]):
        return
    verb, raw = m.group(1).lower(), m.group(2)
    names = take_names(raw)
    if not names:
        # "going to sleep" and "visit my parents" are not destinations; "trip to paris" is.
        if verb in {"trip to", "travel to", "travelling to", "traveling to", "fly to", "flying to"}:
            names = [n for n in (take_name(p, allow_lower=True) for p in re.split(r"\s+and\s+", raw)[:2]) if n]
        for name in names:
            _city(graph, name)
        return
    if len(names) == 2 and " and " not in raw.split(names[1])[0]:
        names = [", ".join(names)]  # "San Francisco, California"
    for name in names:
        _city(graph, name)


def _handle_nights(m: Match[str], graph: KnowledgeGraph, text: str) -> None:
    place = take_name(m.group("place"), allow_lower=text.islower())
    if place:
        _city(graph, place, nights=int(m.group("n")))


def _handle_trip_days(m: Match[str], graph: KnowledgeGraph, text: str) -> None:
    assert_value(graph, "constraint", "trip_days", m.group(1))


def _handle_event(m: Match[str], graph: KnowledgeGraph, text: str) -> None:
    kind = m.group(1).lower()
    place = clean(m.group(2))
    place = place if any(c.isupper() for c in place) else place.title()
    day, at = m.group(3), m.group(4)
    city = graph.upsert("city", place)
    event = graph.upsert(
        "event",
        f"{kind}:{place}:{day}:{at}",
        status=STATUS_ACTIVE,
        data={"kind": kind, "city": place, "day": day, "time": at},
    )
    graph.add_edge(city.id, "has_event", event.id)
    graph.add_edge(event.id, "in_city", city.id)


# ---- money ----
_COUNT_UNITS = r"(?:people|persons?|adults?|kids?|days?|nights?|weeks?|months?|hotels?|cities|rooms?)"
_SPEND = r"spent|spend|paid|pay|book(?:ed|ing)?|bought|costs?"
_SPEND_RE = re.compile(rf"\b(?:{_SPEND}|priced)\b", re.IGNORECASE)
# "I'd like to book ..." is a wish, not money spent.
_INTENT_RE = re.compile(
    r"\b(?:(?:like|want|need|going|plan\w*|hop\w+|able|try\w*)\s+to|(?:could|can|should|might|may|will|would)(?:\s+(?:you|we|I))?)\s+$",
    re.IGNORECASE,
)
_LIMIT_RE = re.compile(
    r"\b(?:under|below|less\s+than|up\s+to|at\s+most|max(?:imum)?|around|about|budget|between)\b", re.IGNORECASE
)
_MONEY_RE = re.compile(MONEY, re.IGNORECASE)
_BUDGET_CHANGE_RE = re.compile(
    rf"\b(increase|raise|extend|decrease|reduce|cut|lower)\b.{{0,20}}\bbudget\b.{{0,20}}\bby\s+(?:{MONEY})",
    re.IGNORECASE,
)
_BUDGET_RES = (
    re.compile(rf"\bbudget\b(?:(?!\b(?:{_SPEND})\b)[^$€£₹]){{0,40}}?(?:{MONEY})", re.IGNORECASE),
    re.compile(
        rf"\bbudget\b[\s:=]*(?:(?:is|was|of|to|now|only|total|max|about|around|roughly|set|at)[\s:=]+){{0,4}}"
        rf"{BARE_NUMBER}\b(?![.,]?\d)(?!\s*-?{_COUNT_UNITS}\b)",
        re.IGNORECASE,
    ),
    re.compile(rf"(?:{MONEY})\s+(?:total\s+)?budget\b", re.IGNORECASE),
)


def _handle_budget(m: Match[str], graph: KnowledgeGraph, text: str) -> None:
    sentence = m.string
    change = _BUDGET_CHANGE_RE.search(sentence)
    if change:
        delta = money_value(change)
        if change.group(1).lower() in {"decrease", "reduce", "cut", "lower"}:
            delta = -delta
        current = graph.compute_budget_state()["total"]
        if current:
            graph.set_budget_total(max(current + delta, 0))
        return
    for pattern in _BUDGET_RES:
        found = pattern.search(sentence)
        if found:
            currency = money_currency(found) if "cur" in pattern.groupindex else None
            graph.set_budget_total(money_value(found), currency=currency)
            return


def _expense_total(sentence: str, amount: float, after: str) -> Optional[float]:
    """Turn "$90 per night" into a total if the sentence says how many nights, else ``None``."""
    rate = re.match(r"\s*(?:/|per\s+|an?\s+|each\s+)(night|day|person)\b", after, re.IGNORECASE)
    if not rate:
        return amount
    unit = {"person": r"(?:people|persons?)"}.get(rate.group(1).lower(), rate.group(1) + "s?")
    count = re.search(rf"\b(\d+)\s+{unit}\b", sentence, re.IGNORECASE)
    return amount * int(count.group(1)) if count else None


def _handle_expense(m: Match[str], graph: KnowledgeGraph, text: str) -> None:
    """Record every amount after a spending verb. Only currency amounts count, except "spent 35 on"."""
    sentence, pos = m.string, m.end()
    if _SPEND_RE.search(sentence[: m.start()]):
        return  # the first spending verb already handled the whole sentence
    if negated(sentence[: m.start()]) or _INTENT_RE.search(sentence[: m.start()]):
        return
    found = list(_MONEY_RE.finditer(sentence, pos))
    if not found:
        bare = re.compile(rf"\s+{BARE_NUMBER}(?=\s+(?:on|for)\b)").match(sentence, pos)
        if bare is None or m.group().lower() not in {"spent", "paid"}:
            return
        found = [bare]
    for hit in found:
        before, after = sentence[pos : hit.start()], sentence[hit.end() :]
        pos = hit.end()
        if _LIMIT_RE.search(before):
            continue
        amount = _expense_total(sentence, money_value(hit), after)
        if amount is None:
            graph.add_warning(f"Skipped a per-unit price without a quantity: {clean(hit.group())}")
            continue
        desc = re.sub(r"^(?:and|an?|the|my|our)\s+|\s+(?:for|at|was|is|of|to|me)$", "", clean(before))
        # In "$200 on flights and $50 on food" the text before $50 describes the previous amount.
        if not desc or re.match(r"(?:on|for|and|at|me)\b", desc):
            tail = re.match(r"\s+(?:on|for)\s+(?:an?\s+|the\s+)?(.+)", after)
            desc = clean(re.split(r"\s+and\s+|,", clause(tail.group(1)))[0]) if tail else ""
        city = next(
            (
                c.name
                for c in graph.iter_type("city", status=STATUS_ACTIVE)
                if c.name.casefold() in sentence.casefold()
                and re.search(rf"\b{re.escape(c.name)}\b", sentence, re.IGNORECASE)
            ),
            None,
        )
        graph.add_expense(amount=amount, description=desc[:40] or "expense", city=city, raw_text=text)


def _handle_activity(m: Match[str], graph: KnowledgeGraph, text: str) -> None:
    name = clean(m.group(1))
    if name:
        graph.upsert("activity", name)


def build_rules() -> List[EntityRule]:
    """Build the rule list. ``extract_entities`` uses a copy that is compiled once at import."""

    def rule(type_: str, pattern: str, handler: Handler, *, in_questions: bool = False) -> EntityRule:
        return EntityRule(type_, re.compile(pattern, re.IGNORECASE), handler, in_questions)

    def past(handler: Callable[..., None]) -> Handler:
        return lambda m, g, t: handler(m, g, t, status=STATUS_HISTORICAL)

    nights = r"(?P<n>\d+)\s+nights?"
    return [
        # People come first so that later rules can recognise known names.
        rule("person", rf"\bmy\s+({_RELATIONS})\s+([A-Za-z]+)\b(.*)", _handle_relative),
        rule("person", r"\b([A-Za-z]+)\s+(?:likes|loves|enjoys|prefers)\s+(.+)", _handle_person_likes),
        EntityRule(
            "organization",
            re.compile(r"\b([A-Z][a-z]+)\s+(?:now\s+)?works\s+(?:at|for)\s+(.+)"),
            _handle_person_employer,
        ),
        # Health and diet
        rule("constraint", r"\ballergic\s+to\s+(.+)", _handle_allergy, in_questions=True),
        rule("constraint", r"\bcan(?:not|['’]?t)\s+eat\s+(.+)", _handle_cannot_eat),
        rule("constraint", r"\b(lactose|gluten|fructose|histamine)\s+intoleran(?:t|ce)\b", _handle_intolerance),
        rule("constraint", rf"{I_AM}\s+(?:an?\s+|strictly\s+)?({_DIETS})\b",
             lambda m, g, t: assert_value(g, "constraint", "diet", m.group(1).lower()), in_questions=True),
        rule("constraint", rf"\bI\s+(?:follow|eat|am\s+on)\s+an?\s+({_DIETS})\s+diet\b",
             lambda m, g, t: assert_value(g, "constraint", "diet", m.group(1).lower())),
        # Likes and dislikes
        rule("constraint", rf"\bI\s+{_ADV}(?:love|prefer|enjoy|like|always\s+want)\s+(.+)", _handle_like),
        rule("constraint", rf"\bI\s+{_ADV}(?:hate|dislike|can['’]?t\s+stand|don['’]?t\s+(?:really\s+)?like|avoid)\s+(.+)",
             _handle_dislike),
        rule("constraint", r"\bI\s+used\s+to\s+(?:love|prefer|enjoy|like)\s+(.+)",
             lambda m, g, t: set_preference(g, _category(clause(m.group(1))), clause(m.group(1)),
                                            status=STATUS_HISTORICAL)),
        rule("constraint", r"\bmore\s+interested\s+in\s+(.+)", _handle_interest),
        rule("constraint", rf"{I_AM}\s+interested\s+in\s+(.+)", _handle_interest),
        rule("constraint", r"\b(?:prefer|want)\s+warm\s+weather\b", _constraint("weather_preference", "prefer_warm")),
        # Work, home and identity
        rule("fact", r"\bmy\s+name\s+is\s+([^\W\d_]+(?:['’-][^\W\d_]+)*)\b", _handle_name),
        rule("organization",
             r"\bI\s+(?:(?:now|currently|just)\s+)?(?:work|started\s+working|am\s+working)\s+(?:now\s+)?(?:at|for)\s+(.+)",
             _handle_employer),
        rule("organization", r"\bI\s+(?:used\s+to\s+work|(?:previously\s+|formerly\s+)?worked)\s+(?:at|for)\s+(.+)",
             past(_handle_employer)),
        rule("profile", rf"{I_AM}\s+an?\s+((?:[a-z]+\s+){{0,3}}?(?:student|{_JOBS}))\b(?:\s+(?:at|for)\s+(.+))?", _handle_identity),
        rule("fact", rf"(?:\bI\s+(?:now\s+|currently\s+)?live|{I_AM}\s+(?:now\s+)?(?:based|living)|{I_AM}(?:\s+now)?)\s+in\s+(.+)",
             _handle_location),
        rule("fact", r"\bI\s.{0,80}?\band\s+live\s+in\s+(.+)", _handle_location),
        rule("fact", r"\bI\s+(?:just\s+|recently\s+)?moved\s+to\s+(.+)", _handle_location),
        rule("fact", r"\bI\s+(?:used\s+to\s+live|(?:previously\s+|formerly\s+)?lived)\s+in\s+(.+)", past(_handle_location)),
        # Learning, goals and projects
        rule("fact", r"\bstudying\s+(?!abroad\b)([A-Za-z][A-Za-z ]{2,40})", _fact("education")),
        rule("fact", r"\b(?:study|studying)\s+abroad\b(?:\s+(?:in|to|at|specifically)\s+(.+))?", _handle_study_abroad,
             in_questions=True),
        rule("fact", r"\bmy\s+goal\s+is\s+(?:to\s+)?(?:become\s+|be\s+)?(?:an?\s+)?(.+)", _fact("goal")),
        rule("fact", r"\bI\s+want\s+to\s+become\s+(?:an?\s+)?(.+)", _fact("goal")),
        rule("fact", rf"{I_AM}\s+thinking\s+of\s+(switch)ing\s+to\s+(.+)",
             lambda m, g, t: assert_value(g, "fact", "plan", f"switch to {clause(m.group(2)).lower()}",
                                          certainty="unconfirmed")),
        rule("fact", rf"(?:\bI\s+started\s+(?:learning|with)|{I_AM}\s+learning)\s+(.+)", _fact("learning")),
        rule("fact", r"\bI\s+(?:built|created|developed)\s+an?\s+(.+)", _facts("project")),
        rule("fact", r"\bI\s+(?:struggled?\s+with|got\s+stuck\s+(?:in|on))\s+(.+)", _fact("difficulty")),
        rule("fact", r"\bI(?:\s+have|['’]ve)?\s+(?:completed|finished|took|passed)\s+an?\s+(?:online\s+)?"
             r"(?:course|class|bootcamp|certification)\s+(?:in|on)\s+(.+)", _fact("completed_course")),
        EntityRule(
            "project",
            re.compile(r"\b((?:[Mm]y\s+|[Oo]ur\s+|[Tt]he\s+)?[Pp]roject\s+)?([A-Z][\w-]*)\s+uses\s+(.+)"),
            _handle_project_uses,
        ),
        EntityRule("technology", re.compile(r"\b(?:I|[Ww]e)\s+use\s+(.+)"), _handle_user_uses),
        rule("fact", rf"\b(?:my|the|our)\s+([a-z][\w -]{{1,30}}?)\s+(?:is|are)\s+(?:now\s+)?due\s+(?:on\s+|by\s+)?({_DATE})\b",
             _handle_deadline),
        rule("fact", rf"\b(?:my|the|our)\s+([a-z][\w -]{{1,30}}?)\s+deadline\s+(?:is|was\s+moved\s+to|moved\s+to|changed\s+to)"
             rf"\s+(?:now\s+)?(?:on\s+)?({_DATE})\b", _handle_deadline),
        # Items
        rule("item", r"\bI\s+bought\s+(an?\s+.+)", _handle_bought),
        rule("item", r"\bthe\s+(\w+)\s+is\s+([A-Za-z]+)\b", _handle_item_property),
        rule("item", r"\bthe\s+(\w+)\s+(?:stopped\s+working|broke)\b", _handle_item_status("broken")),
        rule("item", r"\bI\s+might\s+return\s+the\s+(\w+)\b", _handle_item_status("returning")),
        rule("fact", r"\bI\s+contacted\s+(?:customer\s+)?support\b", _handle_support_contact),
        rule("fact", r"\bthey\s+told\s+me\s+to\s+wait\s+(\d+)\s+days\b", _fact("support_wait_days")),
        # Travel
        rule("fact", r"\bplanning\s+a\s+trip\s+with\s+([A-Za-z]+)\b",
             lambda m, g, t: assert_value(g, "fact", "trip_with", m.group(1))
             if m.group(1).lower() not in _NOT_A_PERSON else None),
        rule("fact", r"\b([A-Za-z]+)\s+is\s+not\s+joining\s+us\b",
             lambda m, g, t: assert_value(g, "fact", "not_joining", m.group(1))
             if m.group(1).lower() not in _NOT_A_PERSON else None),
        rule("constraint", r"\bmax(?:imum)?\s+(?:of\s+)?(\d+)\s+activities\b", _constraint("max_activities"),
             in_questions=True),
        rule("constraint", r"\bno\s+packed\s+schedules?\b", _constraint("pace", "no_packed_schedule")),
        rule("constraint", r"\b(\d+)[- ]day\s+trip\b", _handle_trip_days, in_questions=True),
        rule("constraint", r"(?:^|\bplan(?:ning)?\s+)(\d+)\s+days\b", _handle_trip_days, in_questions=True),
        rule("constraint", r"\b(?:trip|travel\w*|visit\w*|vacation|holiday|stay\w*|going\s+to)\b.*\bfor\s+(\d+)\s+days\b",
             _handle_trip_days, in_questions=True),
        rule("city", r"\b(trip\s+to|visit(?:ing)?|going\s+to(?!\s+visit\b)|travel(?:l?ing)?\s+to|fly(?:ing)?\s+to|plan(?:ning)?\s+to)\s+(.+)",
             _handle_destination, in_questions=True),
        rule("city", r"\b(vacation\s+in|holiday\s+in|stay(?:ing)?\s+in)\s+(.+)", _handle_destination, in_questions=True),
        rule("city", rf"\b{nights}\s+in\s+(?P<place>.+)", _handle_nights),
        rule("city", rf"\b(?:in|to)\s+(?P<place>[^\d,.;]+?)\s+for\s+{nights}\b", _handle_nights),
        EntityRule("city", re.compile(r"\b(?P<n>\d+)\s+in\s+(?P<place>[A-Z][^,.;]*)"), _handle_nights),
        rule("event", rf"\b(meeting|interview|appointment|conference)\s+(?:in|at)\s+(.{{2,60}}?)\s+on\s+({_DATE}|\w+)\s+at\s+"
             r"(\d{1,2}(?::\d{2})?\s?(?:am|pm)?)\b", _handle_event),
        rule("activity", r"\b(?:activity|attraction)\s*:\s*([^\n\r]+)", _handle_activity, in_questions=True),
        # Money
        rule("budget", r"\bbudget\b", _handle_budget, in_questions=True),
        rule("expense", _SPEND_RE.pattern, _handle_expense),
    ]


RULES = tuple(build_rules())


def extract_entities(
    turn_text: str, graph: KnowledgeGraph, *, types: Optional[Collection[str]] = None
) -> None:
    """Apply every rule to ``turn_text`` and update ``graph`` in place.

    ``types`` limits which rules run. Tool output is ingested with ``{"activity"}`` so that
    untrusted text cannot write to the user's profile or constraints.
    """
    for sentence in sentences(turn_text):
        question = is_question(sentence)
        for rule in RULES:
            if (types is not None and rule.type not in types) or (question and not rule.in_questions):
                continue
            for m in rule.pattern.finditer(sentence):
                try:
                    rule.handler(m, graph, turn_text)
                except Exception as e:  # one bad rule must not lose the rest of the turn
                    logger.exception("Extraction rule failed (%s)", rule.type)
                    graph.add_warning(f"Extractor rule failed ({rule.type}): {type(e).__name__}")

