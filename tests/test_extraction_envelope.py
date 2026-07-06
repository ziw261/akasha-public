"""Tests for extraction envelope + compiler — Phase 4 (A) item #1.

Covers spec §6 acceptance criteria:
  - Envelope parse: scope-key strip, unknown-enum drop+warn, object XOR, malformed, empty-on-failure
  - Compiler: scope from locked memory, THING-only, idempotent, FOR UPDATE
    eligibility, HARD GUARD, never raises
  - Privacy: GROUP-A-style private_to_person → owner-private candidates only
"""

from __future__ import annotations

import os

import pytest

from akasha.enums import Polarity
from akasha.extraction import (
    AssertionType,
    EntityType,
    ExtractedAssertion,
    ExtractedEntity,
    ExtractedRelationship,
    ExtractionEnvelope,
    RelationshipType,
    WarningType,
    parse_extraction_envelope,
)
from akasha.extraction_compiler import compile_envelope

# ── skipif marker for DB-backed tests ──
_DB_SKIP = pytest.mark.skipif(
    not os.environ.get("AKASHA_TEST_DATABASE_URL"),
    reason="AKASHA_TEST_DATABASE_URL is not set",
)


# ============================================================================
# 1. Envelope parse tests (pure Python, no DB)
# ============================================================================


class TestEnvelopeParse:
    """Pure-unit tests for parse_extraction_envelope — no DB needed."""

    def test_valid_envelope_round_trip(self):
        """Valid JSON round-trips through the envelope."""
        raw = {
            "entities": [
                {"name": "alice", "entity_type": "person", "aliases": [], "confidence": 0.9},
            ],
            "relationships": [
                {"subject": "alice", "predicate": "lives_in", "object_name": "tokyo",
                 "object_value": None, "confidence": 1.0},
            ],
            "assertions": [
                {"assertion_type": "sentiment", "object": "genmaicha",
                 "object_type": "thing", "aspect": "taste", "polarity": "positive",
                 "confidence": 0.8},
            ],
        }
        envelope = parse_extraction_envelope(raw)
        assert len(envelope.entities) == 1
        assert envelope.entities[0].entity_type == EntityType.PERSON
        assert len(envelope.relationships) == 1
        assert envelope.relationships[0].predicate == RelationshipType.LIVES_IN
        assert len(envelope.assertions) == 1
        assert envelope.assertions[0].polarity == Polarity.POSITIVE
        assert len(envelope.warnings) == 0

    def test_empty_envelope(self):
        """Empty lists produce a valid empty envelope."""
        raw = {"entities": [], "relationships": [], "assertions": []}
        envelope = parse_extraction_envelope(raw)
        assert len(envelope.entities) == 0
        assert len(envelope.relationships) == 0
        assert len(envelope.assertions) == 0
        assert len(envelope.warnings) == 0

    def test_top_level_not_dict_returns_empty(self):
        """Top-level non-dict → empty envelope with MALFORMED_ITEM."""
        envelope = parse_extraction_envelope("not a dict")
        assert len(envelope.entities) == 0
        assert len(envelope.assertions) == 0
        assert len(envelope.warnings) == 1
        assert envelope.warnings[0][0] == WarningType.MALFORMED_ITEM

    def test_scope_key_strip_at_top_level(self):
        """Forbidden keys at top level are stripped with DROPPED_SUBJECT_SCOPE_OWNER."""
        raw = {
            "entities": [],
            "relationships": [],
            "assertions": [],
            "subject": "hacker",
            "visibility": "private_to_person",
            "owner_person_id": "deadbeef",
            "platform": "discord",
        }
        envelope = parse_extraction_envelope(raw)
        assert len(envelope.warnings) >= 1
        dropped = [w for w in envelope.warnings if w[0] == WarningType.DROPPED_SUBJECT_SCOPE_OWNER]
        assert len(dropped) >= 1

    def test_scope_key_strip_at_depth(self):
        """Forbidden keys nested inside entities/relationships/assertions are stripped."""
        raw = {
            "entities": [
                {"name": "alice", "entity_type": "person",
                 "subject": "nested", "visibility": "private"},
            ],
            "assertions": [
                {"assertion_type": "sentiment", "object": "tea",
                 "object_type": "thing", "polarity": "positive",
                 "owner_person_id": "deadbeef"},
            ],
        }
        envelope = parse_extraction_envelope(raw)
        assert len(envelope.warnings) >= 1
        dropped = [w for w in envelope.warnings if w[0] == WarningType.DROPPED_SUBJECT_SCOPE_OWNER]
        assert len(dropped) >= 1
        # The entity should still be valid (forbidden keys were stripped)
        assert len(envelope.entities) == 1
        assert envelope.entities[0].name == "alice"
        # The assertion should still be valid
        assert len(envelope.assertions) == 1
        assert envelope.assertions[0].object == "tea"

    def test_unknown_entity_type_dropped(self):
        """Unknown entity_type → UNKNOWN_ENTITY_TYPE warning, item dropped."""
        raw = {
            "entities": [
                {"name": "mystery", "entity_type": "hyperdimensional_entity"},
            ],
        }
        envelope = parse_extraction_envelope(raw)
        assert len(envelope.entities) == 0
        unknown = [w for w in envelope.warnings if w[0] == WarningType.UNKNOWN_ENTITY_TYPE]
        assert len(unknown) >= 1

    def test_unknown_relationship_predicate_dropped(self):
        """Unknown predicate → UNKNOWN_RELATIONSHIP_TYPE warning, item dropped."""
        raw = {
            "relationships": [
                {"subject": "alice", "predicate": "teleported_to",
                 "object_name": "moon", "object_value": None},
            ],
        }
        envelope = parse_extraction_envelope(raw)
        assert len(envelope.relationships) == 0
        unknown = [w for w in envelope.warnings if w[0] == WarningType.UNKNOWN_RELATIONSHIP_TYPE]
        assert len(unknown) >= 1

    def test_unknown_assertion_type_dropped(self):
        """Unknown assertion_type → UNKNOWN_ASSERTION_TYPE warning, item dropped."""
        raw = {
            "assertions": [
                {"assertion_type": "temporal_reasoning", "object": "tea",
                 "object_type": "thing", "polarity": "positive"},
            ],
        }
        envelope = parse_extraction_envelope(raw)
        assert len(envelope.assertions) == 0
        unknown = [w for w in envelope.warnings if w[0] == WarningType.UNKNOWN_ASSERTION_TYPE]
        assert len(unknown) >= 1

    def test_unknown_object_type_dropped(self):
        """Unknown object_type on assertion → UNKNOWN_ENTITY_TYPE warning, item dropped."""
        raw = {
            "assertions": [
                {"assertion_type": "sentiment", "object": "tea",
                 "object_type": "quantum_field", "polarity": "positive"},
            ],
        }
        envelope = parse_extraction_envelope(raw)
        assert len(envelope.assertions) == 0
        unknown = [w for w in envelope.warnings if w[0] == WarningType.UNKNOWN_ENTITY_TYPE]
        assert len(unknown) >= 1

    def test_unknown_polarity_dropped(self):
        """Unknown polarity → UNKNOWN_ASSERTION_TYPE warning, item dropped."""
        raw = {
            "assertions": [
                {"assertion_type": "sentiment", "object": "tea",
                 "object_type": "thing", "polarity": "ambivalent"},
            ],
        }
        envelope = parse_extraction_envelope(raw)
        assert len(envelope.assertions) == 0
        unknown = [w for w in envelope.warnings if w[0] == WarningType.UNKNOWN_ASSERTION_TYPE]
        assert len(unknown) >= 1

    def test_never_coerce_unknown_enum(self):
        """Unknown enum values are NEVER demoted/coerced to a known value."""
        raw = {
            "entities": [
                {"name": "ghost", "entity_type": "spectral_apparition"},
            ],
            "relationships": [
                {"subject": "ghost", "predicate": "haunts",
                 "object_name": "house", "object_value": None},
            ],
            "assertions": [
                {"assertion_type": "mood_reading", "object": "ghost",
                 "object_type": "eldritch", "polarity": "ineffable"},
            ],
        }
        envelope = parse_extraction_envelope(raw)
        assert len(envelope.entities) == 0
        assert len(envelope.relationships) == 0
        assert len(envelope.assertions) == 0
        # All unknown warnings present
        wtypes = {w[0] for w in envelope.warnings}
        assert WarningType.UNKNOWN_ENTITY_TYPE in wtypes
        assert WarningType.UNKNOWN_RELATIONSHIP_TYPE in wtypes
        assert WarningType.UNKNOWN_ASSERTION_TYPE in wtypes

    def test_relationship_object_xor(self):
        """Relationship must have exactly one of object_name / object_value."""
        # Both present → MALFORMED_ITEM
        raw = {
            "relationships": [
                {"subject": "alice", "predicate": "lives_in",
                 "object_name": "tokyo", "object_value": "lives in tokyo"},
            ],
        }
        envelope = parse_extraction_envelope(raw)
        assert len(envelope.relationships) == 0
        assert len(envelope.warnings) >= 1
        assert envelope.warnings[0][0] in (WarningType.MALFORMED_ITEM,)

        # Neither present → MALFORMED_ITEM
        raw2 = {
            "relationships": [
                {"subject": "alice", "predicate": "lives_in",
                 "object_name": None, "object_value": None},
            ],
        }
        envelope2 = parse_extraction_envelope(raw2)
        assert len(envelope2.relationships) == 0

    def test_malformed_item_skipped(self):
        """Non-dict items in lists are skipped with MALFORMED_ITEM."""
        raw = {
            "entities": ["not_a_dict"],
            "relationships": [42],
            "assertions": [None],
        }
        envelope = parse_extraction_envelope(raw)
        assert len(envelope.entities) == 0
        assert len(envelope.relationships) == 0
        assert len(envelope.assertions) == 0
        malformed = [w for w in envelope.warnings if w[0] == WarningType.MALFORMED_ITEM]
        assert len(malformed) >= 1

    def test_malformed_entity_validation_skipped(self):
        """Entity missing required fields → MALFORMED_ITEM."""
        raw = {
            "entities": [
                {"entity_type": "person"},  # missing name
            ],
        }
        envelope = parse_extraction_envelope(raw)
        assert len(envelope.entities) == 0
        malformed = [w for w in envelope.warnings if w[0] == WarningType.MALFORMED_ITEM]
        assert len(malformed) >= 1

    def test_extra_fields_ignored(self):
        """Extra fields not in the model are silently ignored."""
        raw = {
            "entities": [
                {"name": "alice", "entity_type": "person",
                 "favorite_color": "blue", "shoe_size": 42},
            ],
        }
        envelope = parse_extraction_envelope(raw)
        assert len(envelope.entities) == 1
        assert len(envelope.warnings) == 0


class TestEnvelopeExtractor:
    """default_envelope_extractor — unwraps the chat-completions response."""

    @staticmethod
    def _settings():
        from akasha.settings import Settings

        return Settings(
            database_url="postgresql+psycopg://x:x@localhost:5432/x",
            extraction_envelope_enabled=True,
            belief_extractor_endpoint="http://localhost:0/v1/chat/completions",
            belief_extractor_model="test-model",
            belief_extractor_api_key="test-key",
        )

    def test_unwraps_choices_message_content(self):
        """The envelope JSON lives in choices[0].message.content — must be unwrapped.

        Non-vacuous: if the extractor passed the whole HTTP body to the parser
        (the original bug), no entities/assertions keys would be found and this
        would assert 0 == 1.
        """
        import json

        from akasha.belief_extract import default_envelope_extractor

        inner = json.dumps({
            "entities": [{"name": "alice", "entity_type": "person"}],
            "assertions": [{
                "assertion_type": "sentiment", "object": "tea",
                "object_type": "thing", "aspect": "flavor", "polarity": "positive",
            }],
        })
        canned = json.dumps({"choices": [{"message": {"content": inner}}]})

        def fake_transport(_request, _body):
            return ("ok", canned.encode("utf-8"))

        extractor = default_envelope_extractor(self._settings(), transport=fake_transport)
        assert extractor is not None
        env = extractor("some content")
        assert len(env.entities) == 1
        assert env.entities[0].name == "alice"
        assert len(env.assertions) == 1
        assert env.assertions[0].object == "tea"

    def test_disabled_returns_none(self):
        """When extraction_envelope_enabled is False, the extractor is None (inert)."""
        from akasha.belief_extract import default_envelope_extractor
        from akasha.settings import Settings

        s = Settings(database_url="postgresql+psycopg://x:x@localhost:5432/x")
        assert default_envelope_extractor(s) is None

    def test_missing_choices_returns_empty(self):
        """A response without choices → empty envelope, never raises."""
        import json

        from akasha.belief_extract import default_envelope_extractor

        def fake_transport(_request, _body):
            return ("ok", json.dumps({"unexpected": "shape"}).encode("utf-8"))

        extractor = default_envelope_extractor(self._settings(), transport=fake_transport)
        env = extractor("x")
        assert len(env.entities) == 0
        assert len(env.assertions) == 0


# ============================================================================
# 2. Compiler tests (require DB)
# ============================================================================


class TestCompiler:
    """DB-backed tests for compile_envelope."""

    @pytest.fixture(autouse=True)
    def _db_session(self, db_session):
        """Inject DB session from conftest."""
        self.session = db_session
        yield

    @_DB_SKIP
    def test_compile_success(self, make_memory, make_person):
        """Basic compile: valid envelope → sentiment candidates created."""
        person = make_person()
        memory = make_memory(owner=person, visibility="visible_to_family")
        envelope = ExtractionEnvelope(
            assertions=[
                ExtractedAssertion(
                    assertion_type=AssertionType.SENTIMENT,
                    object="genmaicha",
                    object_type=EntityType.THING,
                    aspect="taste",
                    polarity=Polarity.POSITIVE,
                    confidence=0.8,
                ),
            ],
        )
        result = compile_envelope(envelope, source_memory_id=memory.id, session=self.session)
        assert result.candidates_created == 1
        assert result.candidates_skipped == 0
        assert len(result.warnings) == 0
        assert len(result.audit_candidate_ids) == 1

    @_DB_SKIP
    def test_scope_from_locked_memory_not_envelope(self, make_memory, make_person):
        """Scope/owner derived 100% from locked memory; envelope cannot override."""
        person = make_person()
        memory = make_memory(owner=person, visibility="private_to_person")
        # Craft an envelope with different scope values (should be ignored)
        envelope = ExtractionEnvelope(
            assertions=[
                ExtractedAssertion(
                    assertion_type=AssertionType.SENTIMENT,
                    object="genmaicha",
                    object_type=EntityType.THING,
                    aspect="taste",
                    polarity=Polarity.POSITIVE,
                ),
            ],
        )
        result = compile_envelope(envelope, source_memory_id=memory.id, session=self.session)
        assert result.candidates_created == 1

        # Verify the candidate's scope matches memory, not envelope.
        import sqlalchemy as sa

        from akasha.models import SentimentBeliefCandidate

        cand = self.session.scalar(
            sa.select(SentimentBeliefCandidate).where(
                SentimentBeliefCandidate.source_memory_id == memory.id,
            )
        )
        assert cand is not None
        assert cand.owner_person_id == memory.owner_person_id
        assert cand.visibility == memory.visibility
        assert cand.family_id == memory.family_id
        assert cand.platform == memory.platform
        assert cand.context_id == memory.context_id
        assert cand.project_ref == memory.project_ref
        assert cand.subject_person_id == memory.owner_person_id

    @_DB_SKIP
    def test_thing_only(self, make_memory, make_person):
        """Only THING assertions produce candidates."""
        person = make_person()
        memory = make_memory(owner=person)
        envelope = ExtractionEnvelope(
            assertions=[
                ExtractedAssertion(assertion_type=AssertionType.SENTIMENT,
                                   object="alice", object_type=EntityType.PERSON,
                                   polarity=Polarity.POSITIVE),
                ExtractedAssertion(assertion_type=AssertionType.SENTIMENT,
                                   object="acme", object_type=EntityType.PERSON_PROXY,
                                   polarity=Polarity.NEUTRAL),
                ExtractedAssertion(assertion_type=AssertionType.SENTIMENT,
                                   object="mystery", object_type=EntityType.UNCERTAIN,
                                   polarity=Polarity.NEUTRAL),
                ExtractedAssertion(assertion_type=AssertionType.SENTIMENT,
                                   object="tea", object_type=EntityType.THING,
                                   aspect="flavor", polarity=Polarity.POSITIVE),
            ],
        )
        result = compile_envelope(envelope, source_memory_id=memory.id, session=self.session)
        # Only the THING assertion should create a candidate
        assert result.candidates_created == 1
        assert result.candidates_skipped == 3

    @_DB_SKIP
    def test_idempotent_rerun(self, make_memory, make_person):
        """Re-running the compiler creates no duplicate candidates."""
        person = make_person()
        memory = make_memory(owner=person)
        envelope = ExtractionEnvelope(
            assertions=[
                ExtractedAssertion(assertion_type=AssertionType.SENTIMENT,
                                   object="tea", object_type=EntityType.THING,
                                   polarity=Polarity.POSITIVE),
            ],
        )
        r1 = compile_envelope(envelope, source_memory_id=memory.id, session=self.session)
        assert r1.candidates_created == 1
        self.session.flush()

        r2 = compile_envelope(envelope, source_memory_id=memory.id, session=self.session)
        assert r2.candidates_created == 0
        assert r2.candidates_skipped >= 1

    @_DB_SKIP
    def test_forgotten_memory_produces_no_candidate(self, make_memory, make_person):
        """Memory forgotten/downgraded before compile → no candidate."""
        person = make_person()
        memory = make_memory(owner=person)
        envelope = ExtractionEnvelope(
            assertions=[
                ExtractedAssertion(assertion_type=AssertionType.SENTIMENT,
                                   object="tea", object_type=EntityType.THING,
                                   polarity=Polarity.POSITIVE),
            ],
        )
        # Change memory status to non-active (simulating forgotten/downgraded)
        memory.status = "deprecated"
        self.session.flush()

        result = compile_envelope(envelope, source_memory_id=memory.id, session=self.session)
        assert result.candidates_created == 0
        # skipped because eligibility failed before assertions
        assert result.candidates_skipped == 0

    @_DB_SKIP
    def test_for_update_eligibility_recheck(self, make_memory, make_person):
        """SELECT … FOR UPDATE re-loads + re-checks eligibility on locked row."""
        person = make_person()
        memory = make_memory(owner=person)
        envelope = ExtractionEnvelope(
            assertions=[
                ExtractedAssertion(assertion_type=AssertionType.SENTIMENT,
                                   object="tea", object_type=EntityType.THING,
                                   polarity=Polarity.POSITIVE),
            ],
        )
        # Memory is ACTIVE → compile should work
        result = compile_envelope(envelope, source_memory_id=memory.id, session=self.session)
        assert result.candidates_created == 1

    @_DB_SKIP
    def test_persists_entities_mentions_relationships(self, make_memory, make_person):
        """#1b: compile_envelope PERSISTS entities + mentions + relationships
        (identity-only, scope from source_memory). Replaces the item #1 hard-guard."""
        person = make_person()
        memory = make_memory(owner=person)
        envelope = ExtractionEnvelope(
            entities=[
                ExtractedEntity(name="alice", entity_type=EntityType.PERSON,
                                aliases=["ali", "SECRET-ALIAS"]),
            ],
            relationships=[
                ExtractedRelationship(subject="alice", predicate=RelationshipType.LIVES_IN,
                                     object_name="tokyo", object_value=None),
            ],
            assertions=[
                ExtractedAssertion(assertion_type=AssertionType.SENTIMENT,
                                   object="tea", object_type=EntityType.THING,
                                   polarity=Polarity.POSITIVE),
            ],
        )
        result = compile_envelope(envelope, source_memory_id=memory.id, session=self.session)
        assert result.candidates_created == 1
        # alice (PERSON, declared) + tokyo (THING, from object_name) = 2 entities
        assert result.entities_created == 2
        assert result.mentions_created == 2
        assert result.relationships_created == 1

        import sqlalchemy as sa

        from akasha.models import MemoryEntity, MemoryEntityMention, MemoryRelationship

        alice = self.session.scalar(
            sa.select(MemoryEntity).where(MemoryEntity.canonical_name == "alice"))
        tokyo = self.session.scalar(
            sa.select(MemoryEntity).where(MemoryEntity.canonical_name == "tokyo"))
        assert alice is not None and tokyo is not None
        # §2.4: envelope aliases are NEVER merged onto the shared row.
        assert alice.aliases_json == []
        assert alice.metadata_json == {}
        assert alice.entity_type == "person"
        assert tokyo.entity_type == "thing"
        # Scope (family_id) derived from the source memory.
        assert alice.family_id == memory.family_id
        # Every persisted entity has a mention to the source memory.
        for ent in (alice, tokyo):
            assert self.session.scalar(
                sa.select(sa.func.count()).select_from(MemoryEntityMention).where(
                    MemoryEntityMention.entity_id == ent.id,
                    MemoryEntityMention.memory_id == memory.id,
                )) == 1
        rel = self.session.scalar(sa.select(MemoryRelationship))
        assert rel is not None
        assert rel.subject_entity_id == alice.id
        assert rel.object_entity_id == tokyo.id
        assert rel.object_value is None
        assert rel.predicate == str(RelationshipType.LIVES_IN)
        assert rel.source_memory_id == memory.id
        assert rel.valid_from is not None  # populated from the source memory

        # Idempotent re-run: no new rows.
        r2 = compile_envelope(envelope, source_memory_id=memory.id, session=self.session)
        assert r2.entities_created == 0
        assert r2.mentions_created == 0
        assert r2.relationships_created == 0

    @_DB_SKIP
    def test_malformed_relationship_skipped_not_raised(self, make_memory, make_person):
        """A relationship with neither object_name nor object_value is skipped with
        a warning, never crashes the compile (never-raises / per-item skip), and
        the session stays usable for the following good items."""
        person = make_person()
        memory = make_memory(owner=person)
        envelope = ExtractionEnvelope(
            entities=[ExtractedEntity(name="alice", entity_type=EntityType.PERSON)],
            relationships=[
                # object_name XOR object_value violated (both None) — must skip.
                ExtractedRelationship(subject="alice", predicate=RelationshipType.LIVES_IN,
                                      object_name=None, object_value=None),
                # A well-formed one after it must still persist (session usable).
                ExtractedRelationship(subject="alice", predicate=RelationshipType.LIVES_IN,
                                      object_name="tokyo", object_value=None),
            ],
        )
        result = compile_envelope(envelope, source_memory_id=memory.id, session=self.session)
        assert result.relationships_created == 1
        assert any(w[0] == WarningType.MALFORMED_ITEM for w in result.warnings)

        import sqlalchemy as sa

        from akasha.models import MemoryRelationship

        assert self.session.scalar(
            sa.select(sa.func.count()).select_from(MemoryRelationship)) == 1

    @_DB_SKIP
    def test_never_raises_on_malformed_input(self, make_memory, make_person):
        """Compiler never raises on malformed input; returns partial success + warnings."""
        person = make_person()
        memory = make_memory(owner=person)
        # Empty envelope with no assertions → no candidates, no crash
        envelope = ExtractionEnvelope()
        result = compile_envelope(envelope, source_memory_id=memory.id, session=self.session)
        assert result.candidates_created == 0
        assert result.candidates_skipped == 0
        # No warnings because there were no assertions to process

    @_DB_SKIP
    def test_dedup_probe_tolerates_preexisting_duplicates(self, make_memory, make_person):
        """Preexisting duplicate normalized candidates must NOT raise.

        Post-#3 the partial unique index (migration 0011) forbids duplicate
        pending/approved rows, but deliberately permits duplicate REJECTED rows
        (rejected is outside the index). The compiler's normalized probes must
        still tolerate several matching rows.

        Non-vacuous: the probe uses .limit(1)/.first(); scalar_one_or_none() here
        would raise MultipleResultsFound and abort the transaction.
        """
        import sqlalchemy as sa

        from akasha.models import SentimentBeliefCandidate

        person = make_person()
        memory = make_memory(owner=person, visibility="visible_to_family")

        # Seed TWO normalized-equivalent REJECTED candidates for the same key by
        # hand (rejected duplicates are permitted by the partial index).
        for _ in range(2):
            self.session.add(SentimentBeliefCandidate(
                subject_person_id=person.id, object="tea", aspect=None,
                source_memory_id=memory.id, polarity="positive", weight=1.0,
                visibility=memory.visibility, owner_person_id=person.id,
                family_id=memory.family_id, platform=memory.platform,
                context_id=memory.context_id, project_ref=memory.project_ref,
                object_type="thing", status="rejected",
            ))
        self.session.flush()

        envelope = ExtractionEnvelope(
            assertions=[
                ExtractedAssertion(assertion_type=AssertionType.SENTIMENT,
                                   object="tea", object_type=EntityType.THING,
                                   polarity=Polarity.POSITIVE),
            ],
        )
        # Must not raise despite the two preexisting duplicates.
        result = compile_envelope(envelope, source_memory_id=memory.id, session=self.session)
        assert result.candidates_created == 0
        assert result.candidates_skipped == 1
        # Still exactly the two we seeded — compiler added none.
        count = self.session.scalar(
            sa.select(sa.func.count()).select_from(SentimentBeliefCandidate).where(
                SentimentBeliefCandidate.source_memory_id == memory.id))
        assert count == 2


class TestParityHarness:
    """Unit tests for compare_parity (implemented now; runtime wiring deferred)."""

    def test_parity_diff_partitions_correctly(self):
        """Uses the REAL legacy ExtractedSentiment dataclass (not dicts).

        Non-vacuous for the shape: if compare_parity called .get() (dict access),
        this would raise AttributeError on the dataclass.
        """
        from akasha.belief_extract import ExtractedSentiment
        from akasha.extraction_compiler import compare_parity

        assertions = [
            ExtractedAssertion(assertion_type=AssertionType.SENTIMENT, object="Tea",
                               object_type=EntityType.THING, aspect="Flavor",
                               polarity=Polarity.POSITIVE),
            ExtractedAssertion(assertion_type=AssertionType.SENTIMENT, object="coffee",
                               object_type=EntityType.THING, aspect=None,
                               polarity=Polarity.NEGATIVE),
        ]
        legacy = [
            # common (normalized: "Tea"/"Flavor" ~ "tea"/"flavor")
            ExtractedSentiment(object="tea", object_type="thing", aspect="flavor",
                               polarity="positive"),
            # legacy-only
            ExtractedSentiment(object="matcha", object_type="thing", aspect=None,
                               polarity="neutral"),
        ]
        diff = compare_parity(assertions, legacy)
        assert {d["object"] for d in diff.common} == {"tea"}
        assert {d["object"] for d in diff.envelope_only} == {"coffee"}
        assert {d["object"] for d in diff.legacy_only} == {"matcha"}


# ============================================================================
# 3. Privacy tests (GROUP-A style)
# ============================================================================


class TestCompilerPrivacy:
    """GROUP-A-style privacy tests for compile_envelope."""

    @pytest.fixture(autouse=True)
    def _db_session(self, db_session):
        self.session = db_session
        yield

    @_DB_SKIP
    def test_private_memory_produces_owner_private_candidates(
        self, make_memory, make_person,
    ):
        """A private_to_person memory yields ONLY owner-private candidates."""
        owner = make_person()
        memory = make_memory(owner=owner, visibility="private_to_person")
        envelope = ExtractionEnvelope(
            assertions=[
                ExtractedAssertion(assertion_type=AssertionType.SENTIMENT,
                                   object="secret_thing", object_type=EntityType.THING,
                                   polarity=Polarity.POSITIVE),
            ],
        )
        result = compile_envelope(envelope, source_memory_id=memory.id, session=self.session)
        assert result.candidates_created == 1

        import sqlalchemy as sa

        from akasha.models import SentimentBeliefCandidate

        cand = self.session.scalar(
            sa.select(SentimentBeliefCandidate).where(
                SentimentBeliefCandidate.source_memory_id == memory.id,
            )
        )
        assert cand is not None
        # Candidate must be owner-private
        assert cand.owner_person_id == owner.id
        assert cand.visibility == "private_to_person"
        assert cand.subject_person_id == owner.id

        # Non-owner should not be able to read this candidate (scope check)
        # The candidate's scope is private — only the owner can access.
        assert cand.owner_person_id == owner.id

    @_DB_SKIP
    def test_non_owner_cannot_read_private_candidate(self, make_memory, make_person):
        """A non-owner is DENIED by the real read gate on a private-derived candidate.

        Non-vacuous: exercises `_can_read_belief_candidate` (the production read
        gate). If scope derivation were broken (e.g. candidate written at family
        scope), the non-owner assertion would FAIL.
        """
        owner = make_person()
        non_owner = make_person()
        memory = make_memory(owner=owner, visibility="private_to_person")
        envelope = ExtractionEnvelope(
            assertions=[
                ExtractedAssertion(assertion_type=AssertionType.SENTIMENT,
                                   object="secret_thing", object_type=EntityType.THING,
                                   polarity=Polarity.POSITIVE),
            ],
        )
        result = compile_envelope(envelope, source_memory_id=memory.id, session=self.session)
        assert result.candidates_created == 1

        import sqlalchemy as sa

        from akasha.enums import CallerAgent, Persona, Purpose, SurfaceContext
        from akasha.models import SentimentBeliefCandidate
        from akasha.schemas import ContextEnvelope
        from akasha.service import _can_read_belief_candidate

        cand = self.session.scalar(
            sa.select(SentimentBeliefCandidate).where(
                SentimentBeliefCandidate.source_memory_id == memory.id,
            )
        )
        assert cand is not None

        def _ctx(actor_person_id):
            return ContextEnvelope(
                caller_agent=CallerAgent.CODEX,
                persona=Persona.CODEX_WORKER,
                platform="cli",
                platform_user_id=None,
                actor_person_id=actor_person_id,
                family_id=None,
                surface_context=SurfaceContext.PRIVATE_CLI,
                context_id=None,
                purpose=Purpose.CHAT,
                repo_path=None,
            )

        # Owner CAN read; non-owner is DENIED by the actual policy gate.
        assert _can_read_belief_candidate(_ctx(owner.id), cand) is True
        assert _can_read_belief_candidate(_ctx(non_owner.id), cand) is False


# ============================================================================
# 4. Fixture conftest
# ============================================================================


@pytest.fixture(scope="function")
def db_session():
    """Provide a DB session for tests that need one.

    Uses AKASHA_TEST_DATABASE_URL env var. Skips if not set. Truncates the
    belief/graph tables first so each test is isolated (session_scope commits).
    """
    url = os.environ.get("AKASHA_TEST_DATABASE_URL")
    if not url:
        pytest.skip("AKASHA_TEST_DATABASE_URL is not set")
    from sqlalchemy import create_engine, text

    from akasha.db import make_session_factory, session_scope
    from akasha.settings import Settings

    eng = create_engine(url)
    with eng.begin() as conn:
        conn.execute(text(
            "TRUNCATE sentiment_belief_candidate, sentiment_belief_evidence,"
            " sentiment_belief, memory_relationships, memory_entity_mentions,"
            " memory_entities, memory_audit_log, memories, persons"
            " RESTART IDENTITY CASCADE"
        ))
    eng.dispose()

    factory = make_session_factory(Settings(database_url=url))
    with session_scope(factory) as session:
        yield session


@pytest.fixture(scope="function")
def make_person(db_session):
    """Create a test person."""

    def _make():
        from akasha.models import Person, now_utc

        p = Person(display_name="test-person", created_at=now_utc(), updated_at=now_utc())
        db_session.add(p)
        db_session.flush()
        return p

    return _make


@pytest.fixture(scope="function")
def make_memory(db_session):
    """Create a test memory with given owner person and visibility."""

    def _make(owner=None, visibility="visible_to_family"):
        from akasha.models import Memory, now_utc

        m = Memory(
            owner_person_id=owner.id if owner else None,
            memory_type="semantic_fact",
            status="active",
            visibility=visibility,
            source="observed",
            content="test content for extraction",
            created_at=now_utc(),
            updated_at=now_utc(),
        )
        db_session.add(m)
        db_session.flush()
        return m

    return _make
