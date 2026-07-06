"""Typed extraction envelope — pure Pydantic v2, no DB imports.

Phase 4 (A) item #1: the envelope schema + defensive parse function. The
envelope carries NO subject/scope/owner fields (those come from the locked
source memory in the compiler).
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ValidationError

from akasha.enums import Polarity

# ---------------------------------------------------------------------------
# Closed enums — unknown values → warning, never silent schema growth
# ---------------------------------------------------------------------------


class EntityType(StrEnum):
    PERSON = "person"
    PERSON_PROXY = "person_proxy"
    PLACE = "place"
    ORG = "org"
    EVENT = "event"
    THING = "thing"
    UNCERTAIN = "uncertain"


class RelationshipType(StrEnum):
    LIVES_IN = "lives_in"
    WORKS_AT = "works_at"
    PREFERS = "prefers"
    DISLIKES = "dislikes"
    RELATED_TO = "related_to"
    ATTENDED = "attended"
    OWNS = "owns"


class AssertionType(StrEnum):
    SENTIMENT = "sentiment"


class WarningType(StrEnum):
    UNKNOWN_ENTITY_TYPE = "unknown_entity_type"
    UNKNOWN_RELATIONSHIP_TYPE = "unknown_relationship_type"
    UNKNOWN_ASSERTION_TYPE = "unknown_assertion_type"
    LOW_CONFIDENCE = "low_confidence"
    DROPPED_SUBJECT_SCOPE_OWNER = "dropped_subject_scope_owner"
    MALFORMED_ITEM = "malformed_item"


# ---------------------------------------------------------------------------
# Envelope models
# ---------------------------------------------------------------------------


class ExtractedEntity(BaseModel):
    model_config = {"extra": "ignore"}

    name: str
    entity_type: EntityType
    aliases: list[str] = []
    confidence: float = 0.5
    provenance_span: tuple[int, int] | None = None


class ExtractedRelationship(BaseModel):
    model_config = {"extra": "ignore"}

    subject: str
    predicate: RelationshipType
    object_name: str | None = None
    object_value: str | None = None
    confidence: float = 1.0
    provenance_span: tuple[int, int] | None = None


class ExtractedAssertion(BaseModel):
    model_config = {"extra": "ignore"}

    assertion_type: AssertionType
    object: str
    object_type: EntityType
    aspect: str | None = None
    polarity: Polarity
    confidence: float = 0.5
    provenance_span: tuple[int, int] | None = None


class ExtractionEnvelope(BaseModel):
    model_config = {"extra": "ignore"}

    entities: list[ExtractedEntity] = []
    relationships: list[ExtractedRelationship] = []
    assertions: list[ExtractedAssertion] = []
    warnings: list[tuple[WarningType, str]] = []


# ---------------------------------------------------------------------------
# Forbidden scope keys — stripped recursively BEFORE Pydantic parsing
# ---------------------------------------------------------------------------

# NOTE: bare "subject" is deliberately NOT forbidden — it is the structural
# subject-entity field on ExtractedRelationship. Only identity/scope keys are
# stripped; the compiler derives subject_person_id/scope from the locked source
# memory regardless, so these keys can never influence storage (defense-in-depth
# + a DROPPED_SUBJECT_SCOPE_OWNER warning for observability).
_FORBIDDEN_KEYS = frozenset({
    "subject_person_id",
    "owner",
    "owner_person_id",
    "scope",
    "visibility",
    "family_id",
    "context_id",
    "project_ref",
    "platform",
})

# Known enum lookup for UNKNOWN_* warning generation.
_KNOWN_ENTITY_TYPES = frozenset(EntityType)
_KNOWN_RELATIONSHIP_TYPES = frozenset(RelationshipType)
_KNOWN_ASSERTION_TYPES = frozenset(AssertionType)

# ── Recursive scope-key strip ──


def _strip_forbidden_keys(
    obj: Any, depth: int = 0, *, _found: list | None = None,
) -> Any:
    """Recursively remove forbidden scope keys at any depth.

    Returns (cleaned_object, found_flag).  Operates on a COPY so the
    caller's dict is never mutated.
    """
    if _found is None:
        _found = []

    if isinstance(obj, dict):
        cleaned = {}
        for k, v in obj.items():
            if isinstance(k, str) and k in _FORBIDDEN_KEYS:
                _found.append(k)
                continue  # drop the key-value pair
            cleaned[k] = _strip_forbidden_keys(v, depth + 1, _found=_found)
        return cleaned
    if isinstance(obj, list):
        return [_strip_forbidden_keys(item, depth + 1, _found=_found) for item in obj]
    return obj


# ── Parse function ──


def parse_extraction_envelope(raw: Any) -> ExtractionEnvelope:
    """Parse raw decoded JSON into an ExtractionEnvelope.

    Steps (mirrors spec §4.1):
      1. Recursive scope-key pre-strip at any depth.
      2. Malformed items → skip + MALFORMED_ITEM warning.
      3. Unknown enum strings → drop item + matching UNKNOWN_* warning.
         NEVER demote/coerce.
      4. Relationship object_name XOR object_value enforced.
      5. Top-level failure → empty envelope.
    Never raises.
    """
    if not isinstance(raw, dict):
        return ExtractionEnvelope(
            warnings=[(WarningType.MALFORMED_ITEM, "top-level value is not a dict")]
        )

    # ── Step 1: recursive scope-key pre-strip ──
    found_forbidden: list[str] = []
    cleaned = _strip_forbidden_keys(raw, _found=found_forbidden)

    warnings: list[tuple[WarningType, str]] = []
    if found_forbidden:
        warnings.append((
            WarningType.DROPPED_SUBJECT_SCOPE_OWNER,
            f"dropped {len(found_forbidden)} forbidden key(s): {sorted(set(found_forbidden))}",
        ))

    # ── Parse entities ──
    entities: list[ExtractedEntity] = []
    for i, item in enumerate(cleaned.get("entities", []) or []):
        if not isinstance(item, dict):
            warnings.append((WarningType.MALFORMED_ITEM, f"entities[{i}] not a dict"))
            continue
        # Check unknown entity_type
        et = item.get("entity_type")
        if et is not None and et not in _KNOWN_ENTITY_TYPES:
            warnings.append((
                WarningType.UNKNOWN_ENTITY_TYPE,
                f"entities[{i}]: unknown entity_type '{et}'",
            ))
            continue
        try:
            entities.append(ExtractedEntity(**item))
        except ValidationError:
            warnings.append((WarningType.MALFORMED_ITEM, f"entities[{i}] failed validation"))

    # ── Parse relationships ──
    relationships: list[ExtractedRelationship] = []
    for i, item in enumerate(cleaned.get("relationships", []) or []):
        if not isinstance(item, dict):
            warnings.append((WarningType.MALFORMED_ITEM, f"relationships[{i}] not a dict"))
            continue
        # Check unknown predicate
        pred = item.get("predicate")
        if pred is not None and pred not in _KNOWN_RELATIONSHIP_TYPES:
            warnings.append((
                WarningType.UNKNOWN_RELATIONSHIP_TYPE,
                f"relationships[{i}]: unknown predicate '{pred}'",
            ))
            continue
        # object_name XOR object_value
        has_name = item.get("object_name") is not None
        has_value = item.get("object_value") is not None
        if has_name == has_value:
            warnings.append((
                WarningType.MALFORMED_ITEM,
                f"relationships[{i}]: object_name XOR object_value required",
            ))
            continue
        try:
            relationships.append(ExtractedRelationship(**item))
        except ValidationError:
            warnings.append((WarningType.MALFORMED_ITEM, f"relationships[{i}] failed validation"))

    # ── Parse assertions ──
    assertions: list[ExtractedAssertion] = []
    for i, item in enumerate(cleaned.get("assertions", []) or []):
        if not isinstance(item, dict):
            warnings.append((WarningType.MALFORMED_ITEM, f"assertions[{i}] not a dict"))
            continue
        # Check unknown assertion_type
        at = item.get("assertion_type")
        if at is not None and at not in _KNOWN_ASSERTION_TYPES:
            warnings.append((
                WarningType.UNKNOWN_ASSERTION_TYPE,
                f"assertions[{i}]: unknown assertion_type '{at}'",
            ))
            continue
        # Check unknown object_type
        ot = item.get("object_type")
        if ot is not None and ot not in _KNOWN_ENTITY_TYPES:
            warnings.append((
                WarningType.UNKNOWN_ENTITY_TYPE,
                f"assertions[{i}]: unknown object_type '{ot}'",
            ))
            continue
        # Check polarity is known
        pol = item.get("polarity")
        if pol is not None:
            try:
                Polarity(pol)
            except ValueError:
                warnings.append((
                    WarningType.UNKNOWN_ASSERTION_TYPE,
                    f"assertions[{i}]: unknown polarity '{pol}'",
                ))
                continue
        try:
            assertions.append(ExtractedAssertion(**item))
        except ValidationError:
            warnings.append((WarningType.MALFORMED_ITEM, f"assertions[{i}] failed validation"))

    return ExtractionEnvelope(
        entities=entities,
        relationships=relationships,
        assertions=assertions,
        warnings=warnings,
    )
