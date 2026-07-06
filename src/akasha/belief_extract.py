"""Belief extraction interface — injectable, no live LLM in this slice.

Phase 4 (A)-3 v1f-CORE: the extractor is a SYSTEM job (no human actor) that
proposes beliefs from a memory's content. This file defines the typed result
and the callable contract. The live LLM implementation is deferred.

Privacy-critical: subject + scope fields are ABSENT from ExtractedSentiment.
The system sets subject=memory.owner and scope=memory (never from the LLM).
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from sqlalchemy import select
from sqlalchemy.orm import Session

from akasha.extraction import ExtractionEnvelope, parse_extraction_envelope
from akasha.settings import Settings

# ---------------------------------------------------------------------------
# Typed result
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExtractedSentiment:
    """One extracted sentiment from memory content.

    NOTE: NO subject / scope / owner fields. The LLM cannot choose those;
    the system sets subject=memory.owner and scope=memory (the cited memory's
    scope columns).
    """

    object: str
    object_type: str  # one of ObjectType values
    aspect: str | None
    polarity: str  # "positive", "negative", "neutral"


# ---------------------------------------------------------------------------
# Callable contract
# ---------------------------------------------------------------------------


class SentimentExtractor(Protocol):
    """Callable protocol: takes memory content, returns extracted sentiments.

    The concrete implementation (live LLM) is NOT in this slice. Tests use a
    deterministic mock.
    """

    def __call__(self, content: str) -> list[ExtractedSentiment]: ...


# Alias for convenience.
SentimentExtractorFn = Callable[[str], list[ExtractedSentiment]]


# ---------------------------------------------------------------------------
# Normalization helper
# ---------------------------------------------------------------------------

_WHITESPACE_RE = re.compile(r"\s+")


def normalize(s: str) -> str:
    """Lowercase + strip + collapse whitespace for dedupe keys."""
    return _WHITESPACE_RE.sub(" ", s.strip().lower())


# ---------------------------------------------------------------------------
# Memory-aware extractor type alias (Phase 4 (A) item #2)
# ---------------------------------------------------------------------------

MemorySentimentExtractor = Callable[[Session, object], list[ExtractedSentiment]]


# ---------------------------------------------------------------------------
# A2: deterministic affect-aggregation extractor
# ---------------------------------------------------------------------------

# Entity-type → object_type mapping (P0: person/person_proxy NEVER to thing)
_ENTITY_TYPE_TO_OBJECT_TYPE = {
    "person": "person",
    "person_proxy": "person_proxy",
    "place": "thing",
    "org": "thing",
    "event": "thing",
    "thing": "thing",
}


def deterministic_affect_extractions(
    session: Session,
    memory: object,
    *,
    threshold: float = 0.15,
) -> list[ExtractedSentiment]:
    """Deterministic affect-aggregation: attribute the memory's STORED valence to
    each DISTINCT entity persisted as mentioned in this memory. No LLM. Reproducible
    over persisted DB state. Returns [] when there is no affect signal or no mentions.
    """
    from akasha.models import MemoryEntity, MemoryEntityMention

    # ── Read stored valence ──
    valence = getattr(memory, "valence", None)
    if valence is None:
        return []

    # ── Polarity from valence with INCLUSIVE thresholds ──
    if valence >= threshold:
        polarity = "positive"
    elif valence <= -threshold:
        polarity = "negative"
    else:
        # abs(valence) < threshold → skip neutral
        return []

    # ── Query DISTINCT entities mentioned in THIS memory ──
    rows = session.execute(
        select(MemoryEntity.entity_type, MemoryEntity.canonical_name)
        .join(
            MemoryEntityMention,
            MemoryEntityMention.entity_id == MemoryEntity.id,
        )
        .where(MemoryEntityMention.memory_id == memory.id)
    ).all()

    if not rows:
        return []

    # ── Map entity_type → object_type; dedupe by (norm, object_type) ──
    seen: set[tuple[str, str]] = set()
    results: list[ExtractedSentiment] = []

    for entity_type, canonical_name in rows:
        # Map entity_type (string) → object_type
        obj_type = _ENTITY_TYPE_TO_OBJECT_TYPE.get(entity_type)
        if obj_type is None:
            continue  # skip uncategorized / uncertain

        norm = normalize(canonical_name)
        if not norm:
            continue

        # Dedupe: keep first only
        key = (norm, obj_type)
        if key in seen:
            continue
        seen.add(key)

        results.append(
            ExtractedSentiment(
                object=canonical_name,
                object_type=obj_type,
                aspect=None,
                polarity=polarity,
            )
        )

    # ── Sort by (normalize(object), object_type) for stable output ──
    results.sort(key=lambda r: (normalize(r.object), r.object_type))
    return results


# ---------------------------------------------------------------------------
# Live LLM extractor (Phase 4 (A)-3 v1f-PLUMBING)
# ---------------------------------------------------------------------------

_EXTRACTION_SYSTEM_PROMPT = """You are a sentiment extraction system. From the given text, extract sentiments about NON-PERSON things only.

Return a STRICT JSON array — no markdown, no commentary. Each element has:
{"object": str, "object_type": "thing"|"person"|"person_proxy"|"uncertain", "aspect": str|null, "polarity": "positive"|"negative"|"neutral"}

Guidelines:
- object: the thing being evaluated (canonical form, lowercase). ONLY non-person things.
- object_type: use "thing" for objects/concepts/items; "person" for real persons; "person_proxy" for organizations/teams/groups; "uncertain" when unsure.
- aspect: optional specific facet (taste, performance, price, etc.) or null for overall.
- polarity: the sentiment direction.
- Skip subjective pronouns, vague references, and non-evaluative statements.
- Return an empty array [] if nothing to extract."""  # noqa: E501


def default_sentiment_extractor(
    settings: Settings,
    *,
    transport: Callable | None = None,
) -> SentimentExtractor | None:
    """Build a live LLM-based SentimentExtractor, or None if disabled.

    Returns None when:
      - belief_extraction_enabled is False
      - endpoint or model is missing

    The returned callable POSTs to the chat/completions endpoint using stdlib
    urllib (mirroring embeddings.py pattern). On ANY error it returns []
    (best-effort, never raises into the worker).

    ``transport`` is injectable for tests: a callable(request, body_bytes) that
    returns (status, body_bytes). Default is real urllib.
    """
    if not settings.belief_extraction_enabled:
        return None
    endpoint = settings.belief_extractor_endpoint
    model = settings.belief_extractor_model
    if not endpoint or not model:
        return None

    api_key = settings.belief_extractor_api_key or ""
    timeout = settings.belief_extractor_timeout_seconds

    def extractor(content: str) -> list[ExtractedSentiment]:
        try:
            messages = [
                {"role": "system", "content": _EXTRACTION_SYSTEM_PROMPT},
                {"role": "user", "content": content},
            ]
            body = json.dumps(
                {"model": model, "messages": messages, "temperature": 0.0}
            ).encode("utf-8")
            request = urllib.request.Request(
                endpoint,
                data=body,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                method="POST",
            )

            # Resolve transport
            if transport is not None:
                status, resp_body = transport(request, body)
            else:
                try:
                    with urllib.request.urlopen(request, timeout=timeout) as response:
                        resp_body = response.read()
                    status = "ok"
                except urllib.error.URLError:
                    return []

            if status != "ok":
                return []

            try:
                payload = json.loads(
                    resp_body.decode("utf-8") if isinstance(resp_body, bytes) else resp_body
                )
            except (json.JSONDecodeError, UnicodeDecodeError):
                return []

            try:
                choices = payload.get("choices", [])
                if not choices:
                    return []
                raw_content = choices[0].get("message", {}).get("content", "")
                if not raw_content:
                    return []
                parsed = json.loads(raw_content)
            except (KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError):
                return []

            if not isinstance(parsed, list):
                return []

            results: list[ExtractedSentiment] = []
            for item in parsed:
                if not isinstance(item, dict):
                    continue
                obj = item.get("object")
                obj_type = item.get("object_type")
                aspect = item.get("aspect")
                polarity = item.get("polarity")
                # Validate required fields
                if not isinstance(obj, str) or not obj:
                    continue
                if obj_type not in ("thing", "person", "person_proxy", "uncertain"):
                    continue
                if polarity not in ("positive", "negative", "neutral"):
                    continue
                results.append(
                    ExtractedSentiment(
                        object=obj,
                        object_type=obj_type,
                        aspect=aspect if isinstance(aspect, str) else None,
                        polarity=polarity,
                    )
                )
            return results
        except Exception:
            return []

    return extractor


# ---------------------------------------------------------------------------
# Envelope extractor (Phase 4 (A) item #1 — default-OFF shadow mode)
# ---------------------------------------------------------------------------

_ENVELOPE_SYSTEM_PROMPT = """You are an extraction system. From the given text, extract entities, relationships, and sentiment assertions into a JSON envelope.

Return a STRICT JSON object — no markdown, no commentary. Schema:
{
  "entities": [
    {"name": str, "entity_type": "person"|"person_proxy"|"place"|"org"|"event"|"thing"|"uncertain", "aliases": [str], "confidence": 0.0-1.0}
  ],
  "relationships": [
    {"subject": str, "predicate": "lives_in"|"works_at"|"prefers"|"dislikes"|"related_to"|"attended"|"owns", "object_name": str|null, "object_value": str|null, "confidence": 0.0-1.0}
  ],
  "assertions": [
    {"assertion_type": "sentiment", "object": str, "object_type": "person"|"person_proxy"|"place"|"org"|"event"|"thing"|"uncertain", "aspect": str|null, "polarity": "positive"|"negative"|"neutral", "confidence": 0.0-1.0}
  ]
}

Guidelines:
- Use lowercase canonical forms for names.
- entity_type "thing" for objects/concepts/items; "person" for real persons; "person_proxy" for organizations/teams/groups; "uncertain" when unsure.
- relationship: exactly one of object_name or object_value.
- assertion: only "sentiment" type this slice. aspect optional.
- Skip subjective pronouns, vague references, and non-evaluative statements.
- Return {"entities": [], "relationships": [], "assertions": []} if nothing to extract."""  # noqa: E501


def default_envelope_extractor(
    settings: Settings,
    *,
    transport: Callable | None = None,
) -> Callable[[str], ExtractionEnvelope] | None:
    """Build a live LLM-based envelope extractor, or None if disabled.

    Mirrors default_sentiment_extractor exactly (stdlib urllib, temperature 0.0,
    injectable transport). Returns an EMPTY ExtractionEnvelope on any error,
    never raises.

    Gated by extraction_envelope_enabled (default False).
    """
    if not settings.extraction_envelope_enabled:
        return None
    endpoint = settings.belief_extractor_endpoint
    model = settings.belief_extractor_model
    if not endpoint or not model:
        return None

    api_key = settings.belief_extractor_api_key or ""
    timeout = settings.belief_extractor_timeout_seconds

    def extractor(content: str) -> ExtractionEnvelope:
        try:
            messages = [
                {"role": "system", "content": _ENVELOPE_SYSTEM_PROMPT},
                {"role": "user", "content": content},
            ]
            body = json.dumps(
                {"model": model, "messages": messages, "temperature": 0.0}
            ).encode("utf-8")
            request = urllib.request.Request(
                endpoint,
                data=body,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                method="POST",
            )

            # Resolve transport
            if transport is not None:
                status, resp_body = transport(request, body)
            else:
                try:
                    with urllib.request.urlopen(request, timeout=timeout) as response:
                        resp_body = response.read()
                    status = "ok"
                except urllib.error.URLError:
                    return ExtractionEnvelope()

            if status != "ok":
                return ExtractionEnvelope()

            try:
                payload = json.loads(
                    resp_body.decode("utf-8") if isinstance(resp_body, bytes) else resp_body
                )
            except (json.JSONDecodeError, UnicodeDecodeError):
                return ExtractionEnvelope()

            # Unwrap the chat-completions envelope (mirrors default_sentiment_extractor):
            # the model's JSON object lives in choices[0].message.content as a string.
            try:
                choices = payload.get("choices", [])
                if not choices:
                    return ExtractionEnvelope()
                raw_content = choices[0].get("message", {}).get("content", "")
                if not raw_content:
                    return ExtractionEnvelope()
                envelope_json = json.loads(raw_content)
            except (KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError):
                return ExtractionEnvelope()

            # Parse through the envelope parser (handles all validation)
            return parse_extraction_envelope(envelope_json)
        except Exception:
            return ExtractionEnvelope()

    return extractor
