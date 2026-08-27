"""Query understanding: Vietnamese prose -> short English visual phrases.

SigLIP's text tower was trained on image captions, not on the narrative
Vietnamese a person actually types ("Mẩu tin giới thiệu về đàn hổ..."). Feeding
that string in directly works poorly: it is long, contains discourse framing
("Mẩu tin giới thiệu về"), and mixes facts that are never visible in a frame.

So a small LLM rewrites each query into a handful of caption-like English
phrases. The original text is always kept as one more variant  -  SigLIP 2 is
multilingual, and on a failed or unavailable rewrite that fallback is what
keeps search working.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from temporal_video_search.llm import extract_json, get_client

REWRITE_SYSTEM = (
    "You convert search queries into short English image-caption phrases for a "
    "CLIP/SigLIP video retrieval engine. You only describe what a camera could "
    "actually see in a single frame. You never explain, never add commentary, "
    "and you always answer with JSON only."
)

REWRITE_PROMPT = """The user is searching a video archive. Their query may be in Vietnamese.

Query:
\"\"\"{query}\"\"\"

Produce JSON with exactly these keys:
- "english": one clear English sentence describing the scene being searched for.
- "variants": 3 to 5 SHORT English caption phrases (each under 15 words) that a
  frame of this scene might be captioned with. Vary the wording and focus:
  subjects, actions, setting, distinctive objects. Only visible things.
- "keywords": up to 8 short English noun phrases for the key visual entities.
- "keywords_vi": up to 10 Vietnamese content words or short phrases likely to be
  SPOKEN in this clip's narration  -  subjects, place names, distinctive nouns.
  These search the speech transcript, so include facts that are said aloud but
  never shown on screen. If the query is not Vietnamese, translate them.
- "steps": ONLY if the query describes several moments happening one after
  another ("first... then...", "sau đó", "rồi"), a JSON array of 2 to 5 objects in
  chronological order, each with "english" (one short caption phrase for that
  moment) and "variants" (1 to 2 alternative phrasings). If the query describes
  a single moment or scene  -  which is the usual case  -  return an empty array.

Rules:
- Drop framing words like "a news report about", "a video showing", "the clip where".
  Describe the content itself.
- Facts that cannot be seen (names, dates, counts stated in narration) go in
  "keywords"/"keywords_vi", never in the main visual phrase.
- JSON only, no prose before or after.

JSON:"""

EVENTS_SYSTEM = (
    "You convert an ordered list of key events into short English image-caption "
    "phrases for a CLIP/SigLIP video retrieval engine. JSON only."
)

EVENTS_PROMPT = """These are ordered key moments to locate inside one video, in chronological order.
They may be written in Vietnamese.

{events}

Produce a JSON array with one object per event, in the same order, each with:
- "id": the event label exactly as given (e.g. "E1")
- "english": one short English caption phrase (under 15 words) describing what a
  single frame of that exact moment looks like.
- "variants": 2 to 3 alternative short English caption phrases for the same moment.

Describe only what is visible at that instant. JSON array only."""

_EVENT_LINE = re.compile(r"^\s*(E\s*\d+|Event\s*\d+|\d+)\s*[:.\)-]\s*(.+)$", re.IGNORECASE)


#: Words that mark one moment following another. Used only when the LLM rewrite
#: is unavailable, to recover the obvious sequences without a model.
_SEQUENCE_SPLIT = re.compile(
    r"\s*(?:,\s*)?(?:then|after that|next|finally|"
    r"sau đó|sau đấy|rồi thì|rồi|tiếp theo|cuối cùng)\s+",
    re.IGNORECASE,
)


@dataclass
class QueryStep:
    """One moment of a multi-step query, in the order the user wrote it."""

    english: str
    variants: list[str] = field(default_factory=list)

    @property
    def texts(self) -> list[str]:
        seen: set[str] = set()
        unique: list[str] = []
        for text in [self.english, *self.variants]:
            cleaned = " ".join((text or "").split())
            if cleaned and cleaned.lower() not in seen:
                seen.add(cleaned.lower())
                unique.append(cleaned)
        return unique

    def to_dict(self) -> dict[str, Any]:
        return {"english": self.english, "variants": self.variants}


@dataclass
class ExpandedQuery:
    raw: str
    english: str = ""
    variants: list[str] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)
    #: Vietnamese terms for the speech transcript, which is not translated
    keywords_vi: list[str] = field(default_factory=list)
    #: ordered moments, when the query describes a sequence rather than a scene
    steps: list[QueryStep] = field(default_factory=list)
    rewritten: bool = False
    error: str | None = None

    @property
    def ordered(self) -> bool:
        """True when the query asks for several moments in a given order."""
        return len(self.steps) > 1

    @property
    def step_texts(self) -> list[list[str]]:
        """Phrases to embed, grouped by step. One group for a plain query."""
        if self.ordered:
            return [step.texts or [step.english] for step in self.steps]
        return [self.search_texts]

    @property
    def search_texts(self) -> list[str]:
        """Every phrase to embed, de-duplicated, original query included."""
        texts = [self.raw.strip()]
        if self.english:
            texts.append(self.english)
        texts.extend(self.variants)
        if self.keywords:
            texts.append(", ".join(self.keywords[:6]))
        seen: set[str] = set()
        unique: list[str] = []
        for text in texts:
            cleaned = " ".join((text or "").split())
            key = cleaned.lower()
            if cleaned and key not in seen:
                seen.add(key)
                unique.append(cleaned)
        return unique

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw": self.raw,
            "english": self.english,
            "variants": self.variants,
            "keywords": self.keywords,
            "keywords_vi": self.keywords_vi,
            "steps": [step.to_dict() for step in self.steps],
            "ordered": self.ordered,
            "rewritten": self.rewritten,
            "error": self.error,
            "search_texts": self.search_texts,
        }


def expand_query(query: str, use_llm: bool = True) -> ExpandedQuery:
    """Rewrite one free-text query. Never raises  -  falls back to the raw text."""
    expanded = ExpandedQuery(raw=query.strip())
    if not use_llm or not expanded.raw:
        # No rewrite: an explicit sequence is still worth honouring, and the
        # connective split needs no model.
        expanded.steps = _split_steps(expanded.raw)
        return expanded
    try:
        reply = get_client().text(
            REWRITE_PROMPT.format(query=expanded.raw),
            system=REWRITE_SYSTEM,
            max_tokens=400,
            temperature=0.2,
        )
        data = extract_json(reply)
        if isinstance(data, dict):
            expanded.english = str(data.get("english") or "").strip()
            expanded.variants = [str(v).strip() for v in (data.get("variants") or []) if str(v).strip()][:5]
            expanded.keywords = [str(v).strip() for v in (data.get("keywords") or []) if str(v).strip()][:8]
            expanded.keywords_vi = [
                str(v).strip() for v in (data.get("keywords_vi") or []) if str(v).strip()
            ][:10]
            expanded.steps = _parse_steps(data.get("steps"))
            expanded.rewritten = bool(expanded.english or expanded.variants)
        else:
            expanded.error = "LLM did not return JSON"
    except Exception as exc:
        expanded.error = f"{type(exc).__name__}: {exc}"
    if not expanded.steps:
        expanded.steps = _split_steps(expanded.raw)
    return expanded


def _parse_steps(raw: Any) -> list[QueryStep]:
    """Read the rewrite's "steps" array. One step is not a sequence."""
    if not isinstance(raw, list):
        return []
    steps: list[QueryStep] = []
    for entry in raw[:5]:
        if isinstance(entry, dict):
            english = str(entry.get("english") or "").strip()
            variants = [str(v).strip() for v in (entry.get("variants") or []) if str(v).strip()][:2]
        else:
            english, variants = str(entry).strip(), []
        if english:
            steps.append(QueryStep(english=english, variants=variants))
    return steps if len(steps) > 1 else []


def _split_steps(query: str) -> list[QueryStep]:
    """Recover an obvious sequence without the LLM, on temporal connectives.

    Deliberately conservative: it only fires on explicit words like "then" or
    "sau đó". Splitting on commas would turn every descriptive sentence into a
    fake sequence, and an ordering constraint invented from nothing is worse
    than no ordering at all.
    """
    parts = [part.strip(" ,.;") for part in _SEQUENCE_SPLIT.split(query or "")]
    parts = [part for part in parts if len(part.split()) >= 2]
    return [QueryStep(english=part) for part in parts] if len(parts) > 1 else []


def parse_events(text: str) -> list[tuple[str, str]]:
    """Split a TRAKE query into ``(label, description)`` pairs, order preserved.

    Accepts ``E1: ...`` / ``Event 1 - ...`` / ``1. ...`` and also plain lines,
    which get sequential labels. Continuation lines attach to the event above.
    """
    events: list[tuple[str, str]] = []
    for line in (text or "").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        match = _EVENT_LINE.match(stripped)
        if match:
            label = re.sub(r"\s+", "", match.group(1))
            if label.isdigit():
                label = f"E{label}"
            label = label.replace("Event", "E").replace("event", "E").upper()
            events.append((label, match.group(2).strip().rstrip(".")))
        elif events:
            label, description = events[-1]
            events[-1] = (label, f"{description} {stripped}".strip())
        else:
            events.append((f"E{len(events) + 1}", stripped))
    return events


def expand_events(events: list[tuple[str, str]], use_llm: bool = True) -> list[ExpandedQuery]:
    """Rewrite all events in a single LLM call to keep TRAKE latency low."""
    expanded = [ExpandedQuery(raw=description) for _, description in events]
    if not use_llm or not events:
        return expanded

    listing = "\n".join(f"{label}: {description}" for label, description in events)
    try:
        reply = get_client().text(
            EVENTS_PROMPT.format(events=listing),
            system=EVENTS_SYSTEM,
            max_tokens=180 * len(events) + 200,
            temperature=0.2,
        )
        data = extract_json(reply)
        if isinstance(data, list):
            by_id = {}
            for entry in data:
                if isinstance(entry, dict):
                    by_id[re.sub(r"\s+", "", str(entry.get("id", ""))).upper()] = entry
            for position, (label, _description) in enumerate(events):
                entry = by_id.get(label.upper())
                if entry is None and position < len(data) and isinstance(data[position], dict):
                    entry = data[position]
                if not isinstance(entry, dict):
                    continue
                target = expanded[position]
                target.english = str(entry.get("english") or "").strip()
                target.variants = [
                    str(v).strip() for v in (entry.get("variants") or []) if str(v).strip()
                ][:3]
                target.rewritten = bool(target.english or target.variants)
        else:
            for item in expanded:
                item.error = "LLM did not return JSON"
    except Exception as exc:
        for item in expanded:
            item.error = f"{type(exc).__name__}: {exc}"
    return expanded
