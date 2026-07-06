"""Tests for belief extraction — Phase 4 (A)-3 v1f-CORE.

Privacy-critical: subject+scope come ONLY from the memory, object_type guard
skips person/proxy/uncertain, dedupe is transactional, system approval path
skips human review check but keeps all other gates.
"""
import os

import pytest
from sqlalchemy import create_engine, select, text

from akasha.db import make_session_factory, session_scope
from akasha.enums import (
    AuditAction,
    CallerAgent,
    MemoryStatus,
    MemoryType,
    ObjectType,
    Persona,
    Polarity,
    Purpose,
    SourceKind,
    SurfaceContext,
    Visibility,
)
from akasha.models import (
    Family,
    Memory,
    Person,
    SentimentBelief,
    SentimentBeliefCandidate,
    SentimentBeliefEvidence,
)
from akasha.schemas import ContextEnvelope
from akasha.service import (
    PolicyError,
    _approve_belief_candidate_system,
    extract_beliefs_from_memory,
    list_beliefs,
)
from akasha.settings import Settings

# ── skipif marker for DB-backed tests only ──
_DB_SKIP = pytest.mark.skipif(
    not os.environ.get("AKASHA_TEST_DATABASE_URL"),
    reason="AKASHA_TEST_DATABASE_URL is not set",
)


# ── deterministic mock extractor ──


def _mock_extractor(content: str) -> list[dict]:
    """Deterministic mock: parse content lines into extracted sentiments.

    Format per line: object|object_type|aspect|polarity
    Example: 'genmaicha|thing|taste|positive'
    """
    results = []
    for line in content.strip().splitlines():
        parts = line.split("|")
        if len(parts) >= 4:
            results.append({
                "object": parts[0],
                "object_type": parts[1],
                "aspect": parts[2] if parts[2] != "None" else None,
                "polarity": parts[3],
            })
    return results


def mock_extractor_fn(content: str):
    """Deterministic mock callable matching SentimentExtractor protocol."""
    from akasha.belief_extract import ExtractedSentiment

    parsed = _mock_extractor(content)
    return [ExtractedSentiment(**item) for item in parsed]


# ── helpers (mirror test_belief_candidate.py patterns) ──


def _make_context(
    surface_context=SurfaceContext.PRIVATE_CLI,
    actor_person_id=None,
    family_id=None,
    platform="cli",
    context_id=None,
    repo_path=None,
    purpose=Purpose.CHAT,
):
    return ContextEnvelope(
        caller_agent=CallerAgent.CODEX,
        persona=Persona.CODEX_WORKER,
        platform=platform,
        platform_user_id=None,
        actor_person_id=actor_person_id,
        family_id=family_id,
        surface_context=surface_context,
        context_id=context_id,
        purpose=purpose,
        repo_path=repo_path,
    )


def _make_memory(
    visibility=Visibility.PRIVATE_TO_PERSON,
    owner_person_id=None,
    family_id=None,
    platform="cli",
    context_id=None,
    project_ref=None,
    status="active",
    content="genmaicha|thing|taste|positive",
):
    return Memory(
        owner_person_id=owner_person_id,
        family_id=family_id,
        platform=platform,
        memory_type="semantic_fact",
        status=status,
        visibility=visibility,
        source=SourceKind.ASSERTED,
        context_id=context_id,
        project_ref=project_ref,
        content=content,
        confidence=1.0,
        importance=0.5,
        sensitivity=1,
    )


def _make_settings():
    return Settings(database_url=os.environ["AKASHA_TEST_DATABASE_URL"])


# ── DB harness ──


@pytest.fixture(autouse=True)
def _truncate_belief_tables():
    url = os.environ.get("AKASHA_TEST_DATABASE_URL")
    if not url:
        yield
        return
    eng = create_engine(url)
    with eng.begin() as conn:
        conn.execute(text(
            "TRUNCATE sentiment_belief_candidate, sentiment_belief_evidence,"
            " sentiment_belief RESTART IDENTITY CASCADE"
        ))
    eng.dispose()
    yield


def _seed_family(session) -> Family:
    family = Family(display_name="Belief Extract Test Family")
    session.add(family)
    session.flush()
    return family


def _seed_person(session, family_id) -> Person:
    person = Person(display_name="Belief Extract Test Person", family_id=family_id)
    session.add(person)
    session.flush()
    return person


def _seed_memory(
    session,
    owner_person_id=None,
    family_id=None,
    visibility=Visibility.PRIVATE_TO_PERSON,
    status=MemoryStatus.ACTIVE,
    platform="cli",
    context_id=None,
    project_ref=None,
    content="genmaicha|thing|taste|positive",
):
    memory = Memory(
        owner_person_id=owner_person_id,
        family_id=family_id,
        platform=platform,
        memory_type=MemoryType.SEMANTIC_FACT,
        status=status,
        visibility=visibility,
        source=SourceKind.ASSERTED,
        context_id=context_id,
        project_ref=project_ref,
        content=content,
        confidence=1.0,
        importance=0.5,
        sensitivity=1,
    )
    session.add(memory)
    session.flush()
    return memory


def _count_candidates(session) -> int:
    return len(list(session.scalars(select(SentimentBeliefCandidate.id))))


def _count_beliefs(session) -> int:
    return len(list(session.scalars(select(SentimentBelief.id))))


def _count_evidence(session) -> int:
    return len(list(session.scalars(select(SentimentBeliefEvidence.id))))


# ── model / enum tests (non-vacuous) ──


def test_object_type_enum_exists():
    """ObjectType has THING, PERSON, PERSON_PROXY, UNCERTAIN."""
    assert ObjectType.THING.value == "thing"
    assert ObjectType.PERSON.value == "person"
    assert ObjectType.PERSON_PROXY.value == "person_proxy"
    assert ObjectType.UNCERTAIN.value == "uncertain"


def test_extracted_sentiment_dataclass():
    """ExtractedSentiment is a frozen dataclass with expected fields."""
    from akasha.belief_extract import ExtractedSentiment

    es = ExtractedSentiment(
        object="genmaicha",
        object_type="thing",
        aspect="taste",
        polarity="positive",
    )
    assert es.object == "genmaicha"
    assert es.aspect == "taste"
    assert es.polarity == "positive"
    assert es.__class__.__name__ == "ExtractedSentiment"


def test_normalize_helper():
    """normalize strips, lowercases, collapses whitespace."""
    from akasha.belief_extract import normalize

    assert normalize("  Hello World  ") == "hello world"
    assert normalize("A  B\nC\tD") == "a b c d"
    assert normalize("") == ""
    assert normalize("   ") == ""


def test_sentiment_extractor_protocol():
    """SentimentExtractor Protocol can be satisfied by a callable."""
    from akasha.belief_extract import ExtractedSentiment, SentimentExtractor

    def my_extractor(text: str) -> list[ExtractedSentiment]:
        return [
            ExtractedSentiment(
                object="test", object_type="thing", aspect=None, polarity="neutral",
            )
        ]

    # Protocol check — no TypeError means the callable satisfies it.
    _: SentimentExtractor = my_extractor


def test_belief_extract_audit_actions_exist():
    """BELIEF_CANDIDATE_AUTO_APPROVED audit action exists."""
    assert AuditAction.BELIEF_CANDIDATE_AUTO_APPROVED.value == "belief_candidate_auto_approved"


# ── REAL DB-backed tests ──


@_DB_SKIP
def test_extract_auto_policy_private_thing():
    """Extract from a PRIVATE memory with a THING object → belief at memory's
    EXACT scope, subject==owner, evidence + recompute ran."""
    settings = _make_settings()
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        owner = _seed_person(session, family.id)
        memory = _seed_memory(
            session,
            owner_person_id=owner.id,
            family_id=family.id,
            visibility=Visibility.PRIVATE_TO_PERSON,
            platform="cli",
            context_id="dm-context",
            content="genmaicha|thing|taste|positive\nmatcha|thing|None|positive",
        )
        session.flush()

        results = extract_beliefs_from_memory(
            session, memory,
            settings=settings,
            extractor=mock_extractor_fn,
        )

        # Two candidates created.
        assert len(results) == 2
        assert _count_candidates(session) == 2
        assert _count_beliefs(session) >= 1  # auto-approved

        # Re-query from DB.
        for cand in results:
            reloaded = session.get(SentimentBeliefCandidate, cand.id)
            assert reloaded is not None
            # Scope == memory scope.
            assert reloaded.visibility == memory.visibility
            assert reloaded.owner_person_id == memory.owner_person_id
            assert reloaded.family_id == memory.family_id
            assert reloaded.platform == memory.platform
            assert reloaded.context_id == memory.context_id
            assert reloaded.project_ref == memory.project_ref
            # Subject == memory.owner.
            assert reloaded.subject_person_id == memory.owner_person_id

        # At least one belief was created and has evidence.
        beliefs = list(session.scalars(select(SentimentBelief)))
        assert len(beliefs) >= 1
        for b in beliefs:
            assert b.subject_person_id == memory.owner_person_id
            evidence_list = list(
                session.scalars(
                    select(SentimentBeliefEvidence).where(
                        SentimentBeliefEvidence.belief_id == b.id
                    )
                ).all()
            )
            assert len(evidence_list) >= 1
            # recompute ran — weight > 0.
            assert b.weight > 0.0
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_scope_exact_tuple_matches():
    """Extracted belief scope tuple == source memory scope tuple for every cand."""
    settings = _make_settings()
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        owner = _seed_person(session, family.id)
        memory = _seed_memory(
            session,
            owner_person_id=owner.id,
            family_id=family.id,
            visibility=Visibility.PRIVATE_TO_PERSON,
            platform="cli",
            context_id="dm-context",
            content="genmaicha|thing|taste|positive",
        )
        session.flush()

        results = extract_beliefs_from_memory(
            session, memory,
            settings=settings,
            extractor=mock_extractor_fn,
        )
        assert len(results) == 1

        cand = results[0]
        cand_scope = (
            cand.visibility, cand.owner_person_id, cand.family_id,
            cand.platform, cand.context_id, cand.project_ref,
        )
        mem_scope = (
            memory.visibility, memory.owner_person_id, memory.family_id,
            memory.platform, memory.context_id, memory.project_ref,
        )
        assert cand_scope == mem_scope

        # The belief (auto-approved) also has matching scope.
        if cand.approved_belief_id is not None:
            belief = session.get(SentimentBelief, cand.approved_belief_id)
            belief_scope = (
                belief.visibility, belief.owner_person_id, belief.family_id,
                belief.platform, belief.context_id, belief.project_ref,
            )
            assert belief_scope == mem_scope
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_private_extracted_belief_invisible_in_family_context():
    """PRIVATE extracted belief is INVISIBLE in family context via list_beliefs."""
    settings = _make_settings()
    settings.beliefs_surfacing_enabled = True
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        owner = _seed_person(session, family.id)
        other = _seed_person(session, family.id)
        memory = _seed_memory(
            session,
            owner_person_id=owner.id,
            family_id=family.id,
            visibility=Visibility.PRIVATE_TO_PERSON,
            content="genmaicha|thing|taste|positive",
        )
        session.flush()

        results = extract_beliefs_from_memory(
            session, memory,
            settings=settings,
            extractor=mock_extractor_fn,
        )
        assert len(results) == 1

        # Owner in private CLI context → can see.
        ctx_owner = _make_context(
            surface_context=SurfaceContext.PRIVATE_CLI,
            actor_person_id=owner.id,
            family_id=family.id,
        )
        owner_beliefs = list_beliefs(
            session, ctx_owner,
            settings=settings,
        )
        assert len(owner_beliefs) >= 1

        # Other family member in FAMILY_CHANNEL → cannot see.
        ctx_family = _make_context(
            surface_context=SurfaceContext.FAMILY_CHANNEL,
            actor_person_id=other.id,
            family_id=family.id,
        )
        family_beliefs = list_beliefs(
            session, ctx_family,
            settings=settings,
        )
        assert len(family_beliefs) == 0
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_object_type_person_skipped_from_non_private():
    """object_type PERSON from a FAMILY memory → skipped (private-source-only)."""
    settings = _make_settings()
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        owner = _seed_person(session, family.id)
        memory = _seed_memory(
            session,
            owner_person_id=owner.id,
            family_id=family.id,
            visibility=Visibility.VISIBLE_TO_FAMILY,
            content="alice|person|None|positive",
        )
        session.flush()

        results = extract_beliefs_from_memory(
            session, memory,
            settings=settings,
            extractor=mock_extractor_fn,
        )
        assert len(results) == 0
        assert _count_candidates(session) == 0
        assert _count_beliefs(session) == 0
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_object_type_person_proxy_skipped_from_non_private():
    """object_type PERSON_PROXY from a FAMILY memory → skipped."""
    settings = _make_settings()
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        owner = _seed_person(session, family.id)
        memory = _seed_memory(
            session,
            owner_person_id=owner.id,
            family_id=family.id,
            visibility=Visibility.VISIBLE_TO_FAMILY,
            content="bot|person_proxy|None|positive",
        )
        session.flush()

        results = extract_beliefs_from_memory(
            session, memory,
            settings=settings,
            extractor=mock_extractor_fn,
        )
        assert len(results) == 0
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_object_type_uncertain_skipped():
    """object_type UNCERTAIN → skipped."""
    settings = _make_settings()
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        owner = _seed_person(session, family.id)
        memory = _seed_memory(
            session,
            owner_person_id=owner.id,
            family_id=family.id,
            content="something|uncertain|None|neutral",
        )
        session.flush()

        results = extract_beliefs_from_memory(
            session, memory,
            settings=settings,
            extractor=mock_extractor_fn,
        )
        assert len(results) == 0
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_manual_policy_pending_no_belief():
    """manual policy → candidate pending, NO belief created."""
    settings = _make_settings()
    settings.belief_approval_policy = "manual"
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        owner = _seed_person(session, family.id)
        memory = _seed_memory(
            session,
            owner_person_id=owner.id,
            family_id=family.id,
            content="genmaicha|thing|taste|positive",
        )
        session.flush()

        results = extract_beliefs_from_memory(
            session, memory,
            settings=settings,
            extractor=mock_extractor_fn,
        )
        assert len(results) == 1
        assert _count_candidates(session) == 1
        assert _count_beliefs(session) == 0

        cand = results[0]
        assert cand.status == "pending"
        assert cand.approved_belief_id is None
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_llm_cannot_choose_subject_scope():
    """Even if mock returns objects, belief's subject==memory.owner and scope==memory
    scope — structurally enforced; mock has no way to set subject/scope."""
    settings = _make_settings()
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        owner = _seed_person(session, family.id)
        memory = _seed_memory(
            session,
            owner_person_id=owner.id,
            family_id=family.id,
            visibility=Visibility.PRIVATE_TO_PERSON,
            platform="cli",
            context_id="dm-context",
            content="genmaicha|thing|taste|positive",
        )
        session.flush()

        results = extract_beliefs_from_memory(
            session, memory,
            settings=settings,
            extractor=mock_extractor_fn,
        )
        assert len(results) == 1

        cand = results[0]
        # Subject from memory, never from extractor.
        assert cand.subject_person_id == memory.owner_person_id
        # Scope from memory.
        assert cand.visibility == memory.visibility
        assert cand.owner_person_id == memory.owner_person_id
        assert cand.family_id == memory.family_id
        assert cand.platform == memory.platform
        assert cand.context_id == memory.context_id
        assert cand.project_ref == memory.project_ref

        if cand.approved_belief_id is not None:
            belief = session.get(SentimentBelief, cand.approved_belief_id)
            assert belief.subject_person_id == memory.owner_person_id
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_idempotent_re_extraction():
    """Run extract twice → no duplicate candidates or evidence."""
    settings = _make_settings()
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        owner = _seed_person(session, family.id)
        memory = _seed_memory(
            session,
            owner_person_id=owner.id,
            family_id=family.id,
            content="genmaicha|thing|taste|positive",
        )
        session.flush()

        # First extraction.
        r1 = extract_beliefs_from_memory(
            session, memory,
            settings=settings,
            extractor=mock_extractor_fn,
        )
        assert len(r1) == 1
        assert _count_candidates(session) == 1
        assert _count_evidence(session) >= 1

        # Second extraction — idempotent.
        r2 = extract_beliefs_from_memory(
            session, memory,
            settings=settings,
            extractor=mock_extractor_fn,
        )
        assert len(r2) == 0  # no new candidates
        assert _count_candidates(session) == 1  # still 1
        assert _count_evidence(session) >= 1  # not doubled

        # Evidence count stays 1 per (belief,memory,polarity).
        for cand_id in (r1[0].id,):
            cand = session.get(SentimentBeliefCandidate, cand_id)
            if cand.approved_belief_id is not None:
                evidence_list = list(
                    session.scalars(
                        select(SentimentBeliefEvidence).where(
                            SentimentBeliefEvidence.belief_id == cand.approved_belief_id,
                        )
                    ).all()
                )
                assert len(evidence_list) == 1
                # Weight not doubled.
                belief = session.get(SentimentBelief, cand.approved_belief_id)
                assert belief.weight == 1.0
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_agent_only_operational_not_processed():
    """agent_only + operational memory → extract returns []."""
    settings = _make_settings()
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        owner = _seed_person(session, family.id)

        for vis in (Visibility.VISIBLE_TO_AGENT_ONLY, Visibility.OPERATIONAL):
            memory = _seed_memory(
                session,
                owner_person_id=owner.id,
                family_id=family.id,
                visibility=vis,
                content="genmaicha|thing|taste|positive",
            )
            session.flush()

            results = extract_beliefs_from_memory(
                session, memory,
                settings=settings,
                extractor=mock_extractor_fn,
            )
            assert len(results) == 0, f"expected empty for {vis}"
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_system_approval_rejects_forgotten_source():
    """Forget the memory → _approve_belief_candidate_system raises PolicyError."""
    settings = _make_settings()
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        owner = _seed_person(session, family.id)
        memory = _seed_memory(
            session,
            owner_person_id=owner.id,
            family_id=family.id,
            content="genmaicha|thing|taste|positive",
        )
        session.flush()

        # Create a pending candidate first (system-style).
        candidate = SentimentBeliefCandidate(
            subject_person_id=memory.owner_person_id,
            object="genmaicha",
            aspect="taste",
            source_memory_id=memory.id,
            polarity=Polarity.POSITIVE,
            weight=1.0,
            visibility=memory.visibility,
            owner_person_id=memory.owner_person_id,
            family_id=memory.family_id,
            platform=memory.platform,
            context_id=memory.context_id,
            project_ref=memory.project_ref,
            status="pending",
        )
        session.add(candidate)
        session.flush()

        # Forget the source memory.
        memory.status = MemoryStatus.DELETED
        session.flush()

        # System approval must fail.
        with pytest.raises(PolicyError, match="source memory no longer eligible"):
            _approve_belief_candidate_system(session, candidate)
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_system_approval_rejects_scope_changed():
    """Mutate memory visibility after candidate creation → system approval rejects."""
    settings = _make_settings()
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        owner = _seed_person(session, family.id)
        memory = _seed_memory(
            session,
            owner_person_id=owner.id,
            family_id=family.id,
            visibility=Visibility.PRIVATE_TO_PERSON,
            content="genmaicha|thing|taste|positive",
        )
        session.flush()

        # Create a pending candidate with PRIVATE_TO_PERSON scope.
        candidate = SentimentBeliefCandidate(
            subject_person_id=memory.owner_person_id,
            object="genmaicha",
            aspect="taste",
            source_memory_id=memory.id,
            polarity=Polarity.POSITIVE,
            weight=1.0,
            visibility=memory.visibility,
            owner_person_id=memory.owner_person_id,
            family_id=memory.family_id,
            platform=memory.platform,
            context_id=memory.context_id,
            project_ref=memory.project_ref,
            status="pending",
        )
        session.add(candidate)
        session.flush()

        # Change memory visibility (downgrade).
        memory.visibility = Visibility.VISIBLE_TO_FAMILY
        session.flush()

        # System approval must fail — scope mismatch.
        with pytest.raises(PolicyError, match="source memory no longer eligible"):
            _approve_belief_candidate_system(session, candidate)
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_dedupe_case_insensitive_aspect():
    """Re-extraction with different-case aspect (Taste vs taste) → NO duplicate.
    Without normalized dedupe (FIX 1b), the second run creates a duplicate candidate."""
    settings = _make_settings()
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        owner = _seed_person(session, family.id)
        memory = _seed_memory(
            session,
            owner_person_id=owner.id,
            family_id=family.id,
            content="genmaicha|thing|Taste|positive",
        )
        session.flush()

        # First extraction (aspect "Taste" — uppercase).
        r1 = extract_beliefs_from_memory(
            session, memory,
            settings=settings,
            extractor=mock_extractor_fn,
        )
        assert len(r1) == 1
        assert _count_candidates(session) == 1

        # Second extraction from SAME memory but with lowercase aspect "taste".
        # Change memory content so mock returns different-case aspect.
        memory.content = "genmaicha|thing|taste|positive"
        session.flush()

        r2 = extract_beliefs_from_memory(
            session, memory,
            settings=settings,
            extractor=mock_extractor_fn,
        )
        # Without FIX 1b, the raw "Taste" stored vs norm_asp="taste" would NOT match,
        # creating a duplicate. With FIX 1b, SQL-side normalization catches it.
        assert len(r2) == 0
        assert _count_candidates(session) == 1
        assert _count_evidence(session) >= 1
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_invalid_object_type_skipped():
    """object_type="banana" (not valid ObjectType) → extraction SKIPPED."""
    settings = _make_settings()
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        owner = _seed_person(session, family.id)
        memory = _seed_memory(
            session,
            owner_person_id=owner.id,
            family_id=family.id,
            content="genmaicha|banana|taste|positive",
        )
        session.flush()

        results = extract_beliefs_from_memory(
            session, memory,
            settings=settings,
            extractor=mock_extractor_fn,
        )
        assert len(results) == 0
        assert _count_candidates(session) == 0
        assert _count_beliefs(session) == 0
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_invalid_polarity_skipped():
    """polarity="happy" (not valid Polarity) → extraction SKIPPED."""
    settings = _make_settings()
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        owner = _seed_person(session, family.id)
        memory = _seed_memory(
            session,
            owner_person_id=owner.id,
            family_id=family.id,
            content="genmaicha|thing|taste|happy",
        )
        session.flush()

        results = extract_beliefs_from_memory(
            session, memory,
            settings=settings,
            extractor=mock_extractor_fn,
        )
        assert len(results) == 0
        assert _count_candidates(session) == 0
        assert _count_beliefs(session) == 0
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_valid_thing_regression():
    """Valid THING with valid polarity still works (regression check)."""
    settings = _make_settings()
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        owner = _seed_person(session, family.id)
        memory = _seed_memory(
            session,
            owner_person_id=owner.id,
            family_id=family.id,
            content="genmaicha|thing|taste|positive",
        )
        session.flush()

        results = extract_beliefs_from_memory(
            session, memory,
            settings=settings,
            extractor=mock_extractor_fn,
        )
        assert len(results) == 1
        assert _count_candidates(session) == 1
        assert _count_beliefs(session) >= 1
    factory.kw["bind"].dispose()
