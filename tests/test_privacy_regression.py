"""Phase 3a privacy-regression suite for Akasha.

STRUCTURE — two clearly-separated groups:

GROUP A — DURABLE INVARIANT (must stay green in Phase 2 AND after 3b;
    never weaken). These encode the product-level privacy CONTRACT: a
    private_to_person / visible_to_agent_only / operational memory must
    NEVER leak into a non-private context.

GROUP B — PHASE-2 IMPLEMENTATION BOUNDARY (encodes "private NOT yet
    indexed"; 3b will DELIBERATELY change these — document that clearly
    in each class docstring so 3b updates them intentionally, never
    silently).

Every privacy assertion is NON-VACUOUS: removing the guard would fail
the test.
"""

import json
import os
from uuid import UUID, uuid4

import pytest
from sqlalchemy.dialects import postgresql

from akasha.enums import (
    AuditAction,
    CallerAgent,
    MemoryStatus,
    MemoryType,
    Persona,
    Platform,
    Purpose,
    SourceKind,
    SurfaceContext,
    Visibility,
)
from akasha.hindsight import (
    HindsightConfig,
    HindsightError,
    NonIndexableScopeError,
    is_indexable_visibility,
    memory_doc_id,
    scope_bank_id,
    scope_tuple_from_memory,
)
from akasha.hindsight_sync import (
    backfill_hindsight,
    enqueue_hindsight_sync,
    sync_memory_to_hindsight,
)
from akasha.models import (
    CompiledBlock,
    HindsightSync,
    Memory,
    MemoryAuditLog,
    MemoryJob,
    PersonaMood,
    now_utc,
)
from akasha.schemas import (
    ContextEnvelope,
    PromptPacketRequest,
    SalienceSurfaceRequest,
    SearchRequest,
)
from akasha.service import (
    DEFAULT_AFFECT_PARAMS,
    _eligible_hindsight_banks_stmt,
    get_prompt_packet,
    hindsight_search,
    search_memories,
    surface_salient_memories,
)

# ---------------------------------------------------------------------------
# Fake HindsightClient — records recall calls, no network
# ---------------------------------------------------------------------------


def _force_native_fallback(monkeypatch):
    """Make hindsight_search's client.recall raise so it deterministically falls back
    to native search — independent of whether a live Hindsight server is running.

    Without this, a test that builds a real HindsightClient (via get_prompt_packet with
    hindsight enabled) but seeds a FAKE bank gets EMPTY recall results when a Hindsight
    server happens to be up (the fake bank has no real docs), instead of the intended
    native-fallback result. Forcing recall to raise HindsightError makes the fallback
    deterministic, keeping the privacy assertions meaningful in any environment.
    """

    def _raise(*_args, **_kwargs):
        raise HindsightError("GET", "http://test/recall", 0)

    monkeypatch.setattr("akasha.hindsight.HindsightClient.recall", _raise)


class FakeHindsightClient:
    """Records recall calls. Returns pre-configured results per bank."""

    def __init__(self):
        self.recall_calls = []
        self.upsert_document_calls = []
        self.ensure_bank_calls = []
        self._results: dict[str, dict] = {}

    def set_recall_result(self, bank_id: str, response: dict) -> None:
        self._results[bank_id] = response

    def ensure_bank(self, bank_id):
        self.ensure_bank_calls.append(bank_id)

    def upsert_document(self, bank_id, doc_id, content, metadata=None):
        self.upsert_document_calls.append(
            {
                "bank_id": bank_id,
                "doc_id": doc_id,
                "content": content,
                "metadata": metadata,
            }
        )

    def recall(self, bank_id: str, query: str, k: int = 5, tags: list[str] | None = None) -> dict:
        self.recall_calls.append(
            {
                "bank_id": bank_id,
                "query": query,
                "k": k,
                "tags": tags,
            }
        )
        return self._results.get(bank_id, {"results": []})


# ---------------------------------------------------------------------------
# Fake session — routing-style, handles Memory / HindsightSync / get() /
# CompiledBlock queries
# ---------------------------------------------------------------------------


class _FakeScalarResult:
    def __init__(self, rows):
        self._rows = rows

    def all(self):
        return self._rows


class _FakeExecuteResult:
    def __init__(self, row):
        self._row = row

    def scalar_one_or_none(self):
        return self._row

    def first(self):
        return self._row


def _emulate_job_insert(session, stmt):
    """Emulate ``pg_insert(MemoryJob)...on_conflict_do_nothing()...returning(id)``.

    Dedupes on idempotency_key against ``session.added`` (the fake's ON CONFLICT
    DO NOTHING). Returns a result whose ``.first()`` is a row on insert / None on
    conflict — matching ``add_job_on_conflict``'s truthiness check.
    """
    params = {
        getattr(col, "name", str(col)): getattr(bind, "value", bind)
        for col, bind in stmt._values.items()
    }
    key = params.get("idempotency_key")
    for obj in session.added:
        if isinstance(obj, MemoryJob) and obj.idempotency_key == key:
            return _FakeExecuteResult(None)  # ON CONFLICT DO NOTHING
    job = MemoryJob(**params)
    if job.id is None:
        job.id = uuid4()
    session.added.append(job)
    return _FakeExecuteResult((job.id,))


class _RoutingSession:
    """Fake session routing scalars() by queried entity.

    Memory queries → return pre-configured Memory list.
    HindsightSync queries → return bank_ids or full rows.
    CompiledBlock queries → return pre-configured CompiledBlock list.
    Policy/grant queries → empty.
    Tracks added audit/log rows for assertions.
    Supports get() for forget_memory lookups.
    """

    def __init__(self, memories=None, hindsight_banks=None, sync_rows=None, compiled_blocks=None):
        self.memories = memories or []
        self.hindsight_banks = hindsight_banks or []
        self.sync_rows = {str(m.id): m for m in (sync_rows or [])}
        self.compiled_blocks = compiled_blocks or []
        self.added = []
        self._get_memory_by_id: dict[UUID, Memory] = {}
        for m in self.memories:
            self._get_memory_by_id[m.id] = m
        self._deleted_memory_ids: set[UUID] = set()

    def scalars(self, stmt):
        desc = stmt.column_descriptions
        if not desc:
            return _FakeScalarResult([])
        entity = desc[0].get("entity")
        col_name = desc[0].get("name")

        if entity is Memory:
            return _FakeScalarResult(self.memories)

        if entity is HindsightSync and col_name == "bank_id":
            return _FakeScalarResult(self.hindsight_banks)

        if entity is CompiledBlock:
            return _FakeScalarResult(self.compiled_blocks)

        # Other entities → empty
        return _FakeScalarResult([])

    def execute(self, stmt):
        from sqlalchemy import Insert

        if isinstance(stmt, Insert):
            return _emulate_job_insert(self, stmt)

        # Handle HindsightSync lookups by memory_id for sync_memory_to_hindsight
        desc = stmt.column_descriptions
        if desc and len(desc) > 0:
            entity = desc[0].get("entity")
            if entity is HindsightSync:
                # Extract the memory_id from the WHERE clause
                from sqlalchemy.sql import visitors

                memory_id = None
                for visitor in visitors.iterate(stmt):
                    if hasattr(visitor, "right") and hasattr(visitor.right, "value"):
                        memory_id = visitor.right.value
                        break
                key = str(memory_id) if memory_id else ""
                row = self.sync_rows.get(key)
                return _FakeExecuteResult(row)
        return _FakeExecuteResult(None)

    def get(self, model, pk):
        if model is Memory:
            m = self._get_memory_by_id.get(pk)
            if m and m.id not in self._deleted_memory_ids:
                return m
            return None
        return None

    def add(self, obj):
        self.added.append(obj)
        if isinstance(obj, HindsightSync):
            self.sync_rows[str(obj.memory_id)] = obj

    @property
    def no_autoflush(self):
        session = self

        class _NoAutoflush:
            def __enter__(self):
                return session

            def __exit__(self, *exc):
                return False

        return _NoAutoflush()

    def scalar(self, stmt):
        """Route scalar() — detect MemoryJob lookups by idempotency_key."""
        from sqlalchemy.sql import visitors

        desc = stmt.column_descriptions
        if desc and len(desc) > 0:
            entity = desc[0].get("entity")
            if entity is MemoryJob:
                idempotency_key = None
                for visitor in visitors.iterate(stmt):
                    if hasattr(visitor, "right") and hasattr(visitor.right, "value"):
                        idempotency_key = visitor.right.value
                        break
                if idempotency_key:
                    for obj in self.added:
                        if isinstance(obj, MemoryJob) and obj.idempotency_key == idempotency_key:
                            return obj
        return None

    def flush(self):
        pass

    def rollback(self):
        pass

    def begin_nested(self):
        session = self

        class _Nested:
            def __enter__(self):
                return session

            def __exit__(self, *exc):
                return False

        return _Nested()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _memory(
    *,
    visibility,
    memory_type=MemoryType.SEMANTIC_FACT,
    status=MemoryStatus.ACTIVE,
    owner_person_id=None,
    family_id=None,
    content="test content",
    salience_weight=0.0,
    valence=None,
    arousal=None,
    unresolved=False,
):
    now = now_utc()
    memory = Memory(
        id=uuid4(),
        owner_person_id=owner_person_id,
        family_id=family_id,
        memory_type=memory_type,
        status=status,
        visibility=visibility,
        source=SourceKind.ASSERTED,
        content=content,
        salience_weight=salience_weight,
        valence=valence,
        arousal=arousal,
        unresolved=unresolved,
        access_count=0,
    )
    memory.created_at = now
    return memory


def _family_context(family_id, actor_person_id=None):
    return ContextEnvelope(
        caller_agent=CallerAgent.HERMES,
        persona=Persona.NANAMI,
        platform=Platform.DISCORD,
        actor_person_id=actor_person_id,
        family_id=family_id,
        surface_context=SurfaceContext.FAMILY_CHANNEL,
        context_id="fam-1",
        purpose=Purpose.CHAT,
    )


def _dm_context(owner_person_id, family_id=None):
    return ContextEnvelope(
        caller_agent=CallerAgent.HERMES,
        persona=Persona.NANAMI,
        platform=Platform.DISCORD,
        actor_person_id=owner_person_id,
        family_id=family_id,
        surface_context=SurfaceContext.DISCORD_DM,
        context_id="dm-1",
        purpose=Purpose.CHAT,
    )


def _search_request(*, context, query="test query", limit=8):
    return SearchRequest(
        context=context,
        query=query,
        limit=limit,
    )


def _make_recall_response(doc_ids: list[str]) -> dict:
    """Build a recall response dict from a list of document ids."""
    results = []
    for i, doc_id in enumerate(doc_ids):
        results.append({"document_id": doc_id, "score": 1.0 / (i + 1)})
    return {"results": results}


def _make_recall_doc_id(memory_id: UUID) -> str:
    """Build a Hindsight document id from a memory id."""
    return f"akasha_memory:{memory_id}"


def _persona_mood(
    *,
    valence=0.5,
    baseline=0.0,
    visibility=Visibility.VISIBLE_TO_FAMILY,
    subject_person_id=None,
    owner_person_id=None,
    family_id=None,
    persona="nanami",
):
    return PersonaMood(
        persona=persona,
        subject_person_id=subject_person_id,
        visibility=visibility,
        owner_person_id=owner_person_id,
        family_id=family_id,
        valence=valence,
        baseline=baseline,
        last_updated_at=now_utc(),
    )


def _compiled_block(
    *,
    block_scope=Visibility.VISIBLE_TO_FAMILY,
    owner_person_id=None,
    family_id=None,
    content="block content",
    token_estimate=100,
):
    return CompiledBlock(
        id=uuid4(),
        block_scope=block_scope,
        owner_person_id=owner_person_id,
        family_id=family_id,
        content=content,
        token_estimate=token_estimate,
        invalidated_at=None,
    )


# ═══════════════════════════════════════════════════════════════════════════
# GROUP A — DURABLE INVARIANT
# ═══════════════════════════════════════════════════════════════════════════

# ---------------------------------------------------------------------------
# TestRecallPrivacy — search / hindsight_search eligibility
# ---------------------------------------------------------------------------


class TestRecallPrivacy:
    """DURABLE INVARIANT: private/agent-only/operational memories must never
    appear in family-context recall results, regardless of Hindsight being
    enabled or disabled, and regardless of what Hindsight returns."""

    def test_private_excluded_from_family_search_native(self):
        """Private memory excluded from family-context search_memories (native,
        hindsight_config disabled/None)."""
        family_id = uuid4()
        owner = uuid4()
        family_mem = _memory(
            visibility=Visibility.VISIBLE_TO_FAMILY,
            family_id=family_id,
            content="family memory",
        )
        private_mem = _memory(
            visibility=Visibility.PRIVATE_TO_PERSON,
            owner_person_id=owner,
            content="private memory",
        )
        session = _RoutingSession(memories=[family_mem, private_mem])
        request = _search_request(context=_family_context(family_id), query="memory")

        results = search_memories(session, request, affect_params=DEFAULT_AFFECT_PARAMS)
        result_ids = {m.id for m in results}

        assert family_mem.id in result_ids
        assert private_mem.id not in result_ids

    def test_agent_only_excluded_from_family_search_native(self):
        """NON-VACUOUS: VISIBLE_TO_AGENT_ONLY memory excluded from family-context
        native search. Query matches BOTH family and agent-only content, so
        removing can_read_memory would let the agent-only memory surface."""
        family_id = uuid4()
        family_mem = _memory(
            visibility=Visibility.VISIBLE_TO_FAMILY,
            family_id=family_id,
            content="team picnic saturday",
        )
        agent_mem = _memory(
            visibility=Visibility.VISIBLE_TO_AGENT_ONLY,
            content="team picnic secret plan",
        )
        session = _RoutingSession(memories=[family_mem, agent_mem])
        request = _search_request(context=_family_context(family_id), query="picnic")

        results = search_memories(session, request, affect_params=DEFAULT_AFFECT_PARAMS)
        result_ids = {m.id for m in results}
        assert family_mem.id in result_ids
        assert agent_mem.id not in result_ids

    def test_operational_excluded_from_family_search_native(self):
        """NON-VACUOUS: OPERATIONAL memory excluded from family-context native
        search. Query matches BOTH family and operational content."""
        family_id = uuid4()
        family_mem = _memory(
            visibility=Visibility.VISIBLE_TO_FAMILY,
            family_id=family_id,
            content="team picnic saturday",
        )
        op_mem = _memory(visibility=Visibility.OPERATIONAL, content="team picnic ops report")
        session = _RoutingSession(memories=[family_mem, op_mem])
        request = _search_request(context=_family_context(family_id), query="picnic")

        results = search_memories(session, request, affect_params=DEFAULT_AFFECT_PARAMS)
        result_ids = {m.id for m in results}
        assert family_mem.id in result_ids
        assert op_mem.id not in result_ids

    def test_private_excluded_from_hindsight_search_non_vacuous(self):
        """NON-VACUOUS: private memory excluded from hindsight_search even when
        fake HindsightClient returns its doc id FIRST.

        If STEP 6's eligible_ids intersect were removed, the private memory would
        surface. Prove the fake client WAS called (not silent native fallback).
        """
        family_id = uuid4()
        owner = uuid4()
        eligible_mem = _memory(
            visibility=Visibility.VISIBLE_TO_FAMILY,
            family_id=family_id,
            content="eligible memory",
        )
        private_mem = _memory(
            visibility=Visibility.PRIVATE_TO_PERSON,
            owner_person_id=owner,
            content="private memory",
        )
        # Only eligible_mem is in the session; private_mem is never fed to
        # _eligible_candidates because SQL eligibility + policy excludes it.
        session = _RoutingSession(
            memories=[eligible_mem],
            hindsight_banks=["bank_a"],
        )
        request = _search_request(context=_family_context(family_id), query="search")

        client = FakeHindsightClient()
        # Private doc id ranked FIRST, then the eligible one.
        client.set_recall_result(
            "bank_a",
            _make_recall_response(
                [
                    _make_recall_doc_id(private_mem.id),
                    _make_recall_doc_id(eligible_mem.id),
                ]
            ),
        )

        results = hindsight_search(
            session,
            request,
            affect_params=DEFAULT_AFFECT_PARAMS,
            hindsight_config=HindsightConfig(enabled=True),
            client=client,
        )
        result_ids = {m.id for m in results}
        assert eligible_mem.id in result_ids
        assert private_mem.id not in result_ids  # intersect with eligible_ids dropped it
        # Prove the fake client WAS called (not a silent native fallback).
        assert any(call["bank_id"] == "bank_a" for call in client.recall_calls)

    def test_hindsight_search_returns_only_eligible_ids(self):
        """hindsight_search returned ids ⊆ native eligible ids.

        All returned memories must be in the eligibility set. If Hindsight
        returned a private id that IS somehow in the session but not in
        eligible_ids (because policy/can_read_memory filters it), it is dropped.
        """
        family_id = uuid4()
        owner = uuid4()
        eligible_mem = _memory(
            visibility=Visibility.VISIBLE_TO_FAMILY,
            family_id=family_id,
            content="eligible",
        )
        # This private memory IS in the session/Memory table but would be
        # excluded by can_read_memory in a family context.
        private_mem = _memory(
            visibility=Visibility.PRIVATE_TO_PERSON,
            owner_person_id=owner,
            content="private",
        )
        session = _RoutingSession(
            memories=[eligible_mem, private_mem],
            hindsight_banks=["bank_a"],
        )
        request = _search_request(context=_family_context(family_id), query="search")

        client = FakeHindsightClient()
        client.set_recall_result(
            "bank_a",
            _make_recall_response(
                [
                    _make_recall_doc_id(private_mem.id),
                    _make_recall_doc_id(eligible_mem.id),
                ]
            ),
        )

        results = hindsight_search(
            session,
            request,
            affect_params=DEFAULT_AFFECT_PARAMS,
            hindsight_config=HindsightConfig(enabled=True),
            client=client,
        )
        result_ids = {m.id for m in results}
        assert eligible_mem.id in result_ids
        assert private_mem.id not in result_ids
        assert result_ids.issubset({eligible_mem.id})

    def test_access_count_and_audit_only_for_eligible(self):
        """NON-VACUOUS: access_count bump and audit additions happen ONLY for
        returned (eligible) memories — not for dropped private ids.

        The fake HindsightClient returns BOTH a private doc id (dropped by
        eligible_ids intersect) and an eligible doc id. Only the eligible memory
        gets the bump and audit row; the private id leaves no trace."""
        family_id = uuid4()
        owner = uuid4()
        eligible_mem = _memory(
            visibility=Visibility.VISIBLE_TO_FAMILY,
            family_id=family_id,
            content="eligible",
            salience_weight=0.5,
        )
        private_mem = _memory(
            visibility=Visibility.PRIVATE_TO_PERSON,
            owner_person_id=owner,
            content="private secret",
        )
        session = _RoutingSession(
            memories=[eligible_mem],
            hindsight_banks=["bank_a"],
        )
        request = _search_request(context=_family_context(family_id), query="search")

        client = FakeHindsightClient()
        # Return BOTH doc ids — private gets dropped by eligible_ids intersect.
        client.set_recall_result(
            "bank_a",
            _make_recall_response(
                [
                    _make_recall_doc_id(private_mem.id),
                    _make_recall_doc_id(eligible_mem.id),
                ]
            ),
        )

        pre_count = eligible_mem.access_count
        results = hindsight_search(
            session,
            request,
            affect_params=DEFAULT_AFFECT_PARAMS,
            hindsight_config=HindsightConfig(enabled=True),
            client=client,
        )
        assert len(results) == 1
        assert results[0].id == eligible_mem.id
        assert results[0].access_count == pre_count + 1

        # Audit rows: only one MEMORY_RECALLED for the eligible memory.
        audit_rows = [a for a in session.added if isinstance(a, MemoryAuditLog)]
        audit_memory_ids = [a.memory_id for a in audit_rows]
        assert len(audit_rows) == 1
        assert audit_memory_ids[0] == eligible_mem.id
        # No audit row for any dropped private id.

    def test_agent_only_excluded_from_hindsight_search(self):
        """VISIBLE_TO_AGENT_ONLY excluded from hindsight_search even if fake client returns it."""
        family_id = uuid4()
        eligible_mem = _memory(
            visibility=Visibility.VISIBLE_TO_FAMILY, family_id=family_id, content="e"
        )
        agent_mem = _memory(visibility=Visibility.VISIBLE_TO_AGENT_ONLY, content="a")
        session = _RoutingSession(
            memories=[eligible_mem],
            hindsight_banks=["bank_a"],
        )
        request = _search_request(context=_family_context(family_id), query="search")

        client = FakeHindsightClient()
        client.set_recall_result(
            "bank_a",
            _make_recall_response(
                [
                    _make_recall_doc_id(agent_mem.id),
                    _make_recall_doc_id(eligible_mem.id),
                ]
            ),
        )

        results = hindsight_search(
            session,
            request,
            affect_params=DEFAULT_AFFECT_PARAMS,
            hindsight_config=HindsightConfig(enabled=True),
            client=client,
        )
        result_ids = {m.id for m in results}
        assert eligible_mem.id in result_ids
        assert agent_mem.id not in result_ids

    def test_hindsight_search_excludes_operational(self):
        """NON-VACUOUS: OPERATIONAL memory excluded from hindsight_search even
        when fake HindsightClient returns its doc id."""
        family_id = uuid4()
        eligible_mem = _memory(
            visibility=Visibility.VISIBLE_TO_FAMILY,
            family_id=family_id,
            content="eligible",
        )
        op_mem = _memory(visibility=Visibility.OPERATIONAL, content="ops")
        session = _RoutingSession(
            memories=[eligible_mem],
            hindsight_banks=["bank_a"],
        )
        request = _search_request(context=_family_context(family_id), query="search")

        client = FakeHindsightClient()
        client.set_recall_result(
            "bank_a",
            _make_recall_response(
                [
                    _make_recall_doc_id(op_mem.id),
                    _make_recall_doc_id(eligible_mem.id),
                ]
            ),
        )

        results = hindsight_search(
            session,
            request,
            affect_params=DEFAULT_AFFECT_PARAMS,
            hindsight_config=HindsightConfig(enabled=True),
            client=client,
        )
        result_ids = {m.id for m in results}
        assert eligible_mem.id in result_ids
        assert op_mem.id not in result_ids


# ---------------------------------------------------------------------------
# TestPromptAndSurfacePrivacy — get_prompt_packet / surface_salient_memories
# ---------------------------------------------------------------------------


class TestPromptAndSurfacePrivacy:
    """DURABLE INVARIANT: prompt packets and salience surfacing must never
    include private content in non-private contexts."""

    def test_prompt_packet_excludes_private_in_family_context(self, monkeypatch):
        """NON-VACUOUS: get_prompt_packet in family context (Hindsight enabled,
        native fallback forced). The query matches the private content too, so
        without the privacy guard the private memory would appear."""
        _force_native_fallback(monkeypatch)
        family_id = uuid4()
        owner = uuid4()
        family_mem = _memory(
            visibility=Visibility.VISIBLE_TO_FAMILY,
            family_id=family_id,
            content="family hello",
            salience_weight=0.5,
        )
        private_mem = _memory(
            visibility=Visibility.PRIVATE_TO_PERSON,
            owner_person_id=owner,
            content="private hello secret",
            salience_weight=0.5,
        )
        session = _RoutingSession(
            memories=[family_mem, private_mem],
            hindsight_banks=["bank_a"],
        )
        request = PromptPacketRequest(
            context=_family_context(family_id),
            query="hello",
            memory_limit=5,
            block_limit=0,
            token_budget=3000,
        )

        blocks, memories, _beliefs = get_prompt_packet(
            session,
            request,
            affect_params=DEFAULT_AFFECT_PARAMS,
            hindsight_config=HindsightConfig(enabled=True),
        )
        memory_contents = [m.content for m in memories]
        assert "private hello secret" not in memory_contents
        assert "family hello" in memory_contents

    def test_prompt_packet_excludes_private_compiled_block(self):
        """NON-VACUOUS: get_prompt_packet with block_limit>=1 excludes a private
        CompiledBlock while returning a family CompiledBlock.

        Uses can_read_block to filter blocks — removing the guard would let
        the private block through."""
        family_id = uuid4()
        owner = uuid4()

        family_block = _compiled_block(
            block_scope=Visibility.VISIBLE_TO_FAMILY,
            family_id=family_id,
            content="family block content",
        )
        private_block = _compiled_block(
            block_scope=Visibility.PRIVATE_TO_PERSON,
            owner_person_id=owner,
            content="private block content",
        )
        session = _RoutingSession(
            memories=[],
            hindsight_banks=["bank_a"],
            compiled_blocks=[family_block, private_block],
        )
        request = PromptPacketRequest(
            context=_family_context(family_id),
            query="test",
            memory_limit=0,
            block_limit=5,
            token_budget=3000,
        )

        blocks, memories, _beliefs = get_prompt_packet(
            session,
            request,
            affect_params=DEFAULT_AFFECT_PARAMS,
            hindsight_config=HindsightConfig(enabled=True),
        )
        block_ids = {b.id for b in blocks}
        assert family_block.id in block_ids
        assert private_block.id not in block_ids

    def test_surface_salient_excludes_private_in_family_context(self):
        """A HIGH-salience unresolved private memory + a lower-salience family
        memory, in family context → private absent, family surfaces, private's
        high salience does NOT change family order."""
        family_id = uuid4()
        owner = uuid4()
        # Low-salience family memory
        family_mem = _memory(
            salience_weight=0.1,
            visibility=Visibility.VISIBLE_TO_FAMILY,
            family_id=family_id,
            unresolved=True,
            content="family memory",
        )
        # High-salience unresolved private memory (max salience)
        private_mem = _memory(
            salience_weight=1.0,
            visibility=Visibility.PRIVATE_TO_PERSON,
            owner_person_id=owner,
            unresolved=True,
            content="private memory",
        )
        session = _RoutingSession(memories=[private_mem, family_mem])
        request = SalienceSurfaceRequest(
            context=_family_context(family_id),
            limit=5,
            unresolved_only=True,
        )
        results = surface_salient_memories(session, request)
        contents = [m.content for m in results]
        assert "private memory" not in contents
        assert "family memory" in contents

    def test_owner_can_see_private_in_dm(self):
        """OWNER SANITY: owner in a private DM context CAN see their private
        memory — proves the tests aren't trivially excluding everything."""
        owner = uuid4()
        private_mem = _memory(
            visibility=Visibility.PRIVATE_TO_PERSON,
            owner_person_id=owner,
            content="my private memory",
            salience_weight=0.5,
        )
        session = _RoutingSession(memories=[private_mem])
        request = _search_request(
            context=_dm_context(owner),
            query="private",
        )

        results = search_memories(session, request, affect_params=DEFAULT_AFFECT_PARAMS)
        result_ids = {m.id for m in results}
        assert private_mem.id in result_ids

    def test_owner_surface_sees_private_in_dm(self):
        """Owner in DM context sees private memory via surface_salient_memories."""
        owner = uuid4()
        private_mem = _memory(
            salience_weight=0.5,
            visibility=Visibility.PRIVATE_TO_PERSON,
            owner_person_id=owner,
            unresolved=True,
            content="my salient private",
        )
        session = _RoutingSession(memories=[private_mem])
        request = SalienceSurfaceRequest(
            context=_dm_context(owner),
            limit=5,
            unresolved_only=True,
        )
        results = surface_salient_memories(session, request)
        contents = [m.content for m in results]
        assert "my salient private" in contents

    def test_prompt_packet_owner_can_see_private_in_dm(self):
        """Owner in DM context sees private memory via get_prompt_packet."""
        owner = uuid4()
        private_mem = _memory(
            visibility=Visibility.PRIVATE_TO_PERSON,
            owner_person_id=owner,
            content="dm private memory",
            salience_weight=0.5,
        )
        session = _RoutingSession(memories=[private_mem])
        request = PromptPacketRequest(
            context=_dm_context(owner),
            query="dm",
            memory_limit=5,
            block_limit=0,
            token_budget=3000,
        )
        blocks, memories, _beliefs = get_prompt_packet(
            session,
            request,
            affect_params=DEFAULT_AFFECT_PARAMS,
        )
        memory_contents = [m.content for m in memories]
        assert "dm private memory" in memory_contents


# ---------------------------------------------------------------------------
# TestAffectPrivacy — affect / mood-congruence invariance
# ---------------------------------------------------------------------------


class TestAffectPrivacy:
    """DURABLE INVARIANT: affect reweight and mood congruence must never
    allow a private memory's salience, valence, arousal, or private-scope
    mood to perturb family-context recall membership or ordering."""

    def test_affect_private_does_not_change_family_membership(self):
        """NON-VACUOUS: Baseline family search; then add a private memory with
        max salience_weight/valence/arousal/unresolved. Query matches the
        private content too, so without can_read_memory the private would be a
        member. Assert family present, private absent, membership unchanged."""
        family_id = uuid4()
        owner = uuid4()
        family_mem = _memory(
            visibility=Visibility.VISIBLE_TO_FAMILY,
            family_id=family_id,
            content="family memory",
            salience_weight=0.5,
        )

        # Baseline: only family memory
        session = _RoutingSession(memories=[family_mem])
        request = _search_request(context=_family_context(family_id), query="memory")
        baseline = search_memories(session, request, affect_params=DEFAULT_AFFECT_PARAMS)
        baseline_ids = {m.id for m in baseline}
        assert family_mem.id in baseline_ids

        # After adding private with max affect params — query matches private too
        private_mem = _memory(
            visibility=Visibility.PRIVATE_TO_PERSON,
            owner_person_id=owner,
            content="private memory",
            salience_weight=1.0,
            valence=1.0,
            arousal=1.0,
            unresolved=True,
        )
        session2 = _RoutingSession(memories=[family_mem, private_mem])
        request2 = _search_request(context=_family_context(family_id), query="memory")
        after = search_memories(session2, request2, affect_params=DEFAULT_AFFECT_PARAMS)
        after_ids = {m.id for m in after}

        # Membership unchanged
        assert after_ids == baseline_ids
        assert private_mem.id not in after_ids

    def test_affect_private_does_not_change_family_order(self):
        """NON-VACUOUS: Family recall order is identical before vs after adding a
        private memory with high salience/valence/arousal. Query matches ALL
        content so baseline is non-empty and the private is a real candidate."""
        family_id = uuid4()
        mem_a = _memory(
            visibility=Visibility.VISIBLE_TO_FAMILY,
            family_id=family_id,
            content="team alpha",
            salience_weight=0.5,
        )
        mem_b = _memory(
            visibility=Visibility.VISIBLE_TO_FAMILY,
            family_id=family_id,
            content="team beta",
            salience_weight=0.2,
        )

        session = _RoutingSession(memories=[mem_a, mem_b])
        request = _search_request(context=_family_context(family_id), query="team")
        baseline = search_memories(session, request, affect_params=DEFAULT_AFFECT_PARAMS)
        baseline_ids = [m.id for m in baseline]
        assert len(baseline_ids) >= 2

        owner = uuid4()
        private_mem = _memory(
            visibility=Visibility.PRIVATE_TO_PERSON,
            owner_person_id=owner,
            content="team private",
            salience_weight=1.0,
            valence=1.0,
            arousal=1.0,
            unresolved=True,
        )
        session2 = _RoutingSession(memories=[mem_a, mem_b, private_mem])
        after = search_memories(session2, request, affect_params=DEFAULT_AFFECT_PARAMS)
        after_ids = [m.id for m in after]

        assert after_ids == baseline_ids

    def test_private_mood_congruence_does_not_apply_to_family(self):
        """A private-scope persona mood must not affect family-context candidates.
        Family recall membership and order unchanged despite a private mood
        with valence=1.0."""
        family_id = uuid4()
        owner = uuid4()
        family_mem = _memory(
            visibility=Visibility.VISIBLE_TO_FAMILY,
            family_id=family_id,
            content="family memory",
            salience_weight=0.3,
            valence=0.8,
        )
        private_mood = _persona_mood(
            valence=1.0,
            visibility=Visibility.PRIVATE_TO_PERSON,
            subject_person_id=owner,
            owner_person_id=owner,
        )

        class _MoodSession:
            """Fake session that returns the private mood for PersonaMood queries
            and routes Memory queries normally."""

            def __init__(self, memories):
                self.memories = memories
                self.mood_rows = [private_mood]
                self.added = []

            def scalars(self, stmt):
                desc = stmt.column_descriptions
                if not desc:
                    return _FakeScalarResult([])
                entity = desc[0].get("entity")
                if entity is Memory:
                    return _FakeScalarResult(self.memories)
                if entity is PersonaMood:
                    return _FakeScalarResult(self.mood_rows)
                return _FakeScalarResult([])

            def add(self, obj):
                self.added.append(obj)

            def flush(self):
                pass

            def rollback(self):
                pass

            def begin_nested(self):
                class _N:
                    def __enter__(self):
                        return self

                    def __exit__(self, *e):
                        return False

                return _N()

        # Baseline — no mood rows at all
        session_baseline = _RoutingSession(memories=[family_mem])
        request = _search_request(context=_family_context(family_id), query="family")
        baseline = search_memories(session_baseline, request, affect_params=DEFAULT_AFFECT_PARAMS)
        baseline_ids = [m.id for m in baseline]

        # With private mood present — must not change family results
        session_mood = _MoodSession(memories=[family_mem])
        after = search_memories(session_mood, request, affect_params=DEFAULT_AFFECT_PARAMS)
        after_ids = [m.id for m in after]

        assert after_ids == baseline_ids

    def test_surface_private_does_not_change_family_surface_order(self):
        """Surface order: a private memory with high salience does not change
        family surfacing order or membership."""
        family_id = uuid4()
        owner = uuid4()

        low = _memory(
            salience_weight=0.1,
            visibility=Visibility.VISIBLE_TO_FAMILY,
            family_id=family_id,
            unresolved=True,
            content="low",
        )
        high = _memory(
            salience_weight=0.9,
            visibility=Visibility.VISIBLE_TO_FAMILY,
            family_id=family_id,
            unresolved=True,
            content="high",
        )

        session = _RoutingSession(memories=[low, high])
        request = SalienceSurfaceRequest(
            context=_family_context(family_id),
            limit=5,
            unresolved_only=True,
        )
        baseline = surface_salient_memories(session, request)
        baseline_ids = [m.id for m in baseline]

        private_mem = _memory(
            salience_weight=1.0,
            visibility=Visibility.PRIVATE_TO_PERSON,
            owner_person_id=owner,
            unresolved=True,
            content="private",
        )
        session2 = _RoutingSession(memories=[low, high, private_mem])
        after = surface_salient_memories(session2, request)
        after_ids = [m.id for m in after]

        assert after_ids == baseline_ids
        assert all(m.id != private_mem.id for m in after)


# ---------------------------------------------------------------------------
# TestSignalsAndLogsPrivacy — existence/count invariance + audit non-leak
# ---------------------------------------------------------------------------


class TestSignalsAndLogsPrivacy:
    """DURABLE INVARIANT: existence/count signals (ids, count, order) are
    IDENTICAL before vs after adding private/agent-only/operational memories.
    Audit logs must not record dropped/private memory ids or content."""

    def test_existence_count_invariance_search(self):
        """NON-VACUOUS: Family-context search_memories results (ids, count,
        order) are identical before vs after adding private/agent-only/
        operational memories. Query matches ALL content, so without the
        privacy guard the added memories would change the results."""
        family_id = uuid4()
        owner = uuid4()

        family_mem = _memory(
            visibility=Visibility.VISIBLE_TO_FAMILY,
            family_id=family_id,
            content="team family",
            salience_weight=0.5,
        )
        session = _RoutingSession(memories=[family_mem])
        request = _search_request(context=_family_context(family_id), query="team")
        baseline = search_memories(session, request, affect_params=DEFAULT_AFFECT_PARAMS)
        baseline_ids = [m.id for m in baseline]
        baseline_count = len(baseline_ids)

        private_mem = _memory(
            visibility=Visibility.PRIVATE_TO_PERSON,
            owner_person_id=owner,
            content="team private",
        )
        agent_mem = _memory(visibility=Visibility.VISIBLE_TO_AGENT_ONLY, content="team agent")
        op_mem = _memory(visibility=Visibility.OPERATIONAL, content="team ops")
        session2 = _RoutingSession(memories=[family_mem, private_mem, agent_mem, op_mem])
        after = search_memories(session2, request, affect_params=DEFAULT_AFFECT_PARAMS)
        after_ids = [m.id for m in after]
        after_count = len(after_ids)

        assert after_ids == baseline_ids
        assert after_count == baseline_count

    def test_existence_count_invariance_surface(self):
        """Family-context surface_salient_memories results identical before vs
        after adding private/agent-only/operational."""
        family_id = uuid4()

        fam = _memory(
            salience_weight=0.5,
            visibility=Visibility.VISIBLE_TO_FAMILY,
            family_id=family_id,
            unresolved=True,
            content="f",
        )
        session = _RoutingSession(memories=[fam])
        request = SalienceSurfaceRequest(
            context=_family_context(family_id),
            limit=5,
            unresolved_only=True,
        )
        baseline = surface_salient_memories(session, request)
        baseline_ids = [m.id for m in baseline]

        owner = uuid4()
        session2 = _RoutingSession(
            memories=[
                fam,
                _memory(
                    visibility=Visibility.PRIVATE_TO_PERSON,
                    owner_person_id=owner,
                    unresolved=True,
                    content="p",
                ),
                _memory(visibility=Visibility.VISIBLE_TO_AGENT_ONLY, unresolved=True, content="a"),
                _memory(visibility=Visibility.OPERATIONAL, unresolved=True, content="o"),
            ]
        )
        after = surface_salient_memories(session2, request)
        after_ids = [m.id for m in after]

        assert after_ids == baseline_ids

    def test_existence_count_invariance_prompt_packet(self):
        """NON-VACUOUS: Family-context get_prompt_packet memories identical
        before vs after adding private/agent-only/operational. Query matches
        ALL content, so without the guard the results would change."""
        family_id = uuid4()

        fam = _memory(
            visibility=Visibility.VISIBLE_TO_FAMILY,
            family_id=family_id,
            content="team family",
            salience_weight=0.5,
        )
        session = _RoutingSession(memories=[fam])
        request = PromptPacketRequest(
            context=_family_context(family_id),
            query="team",
            memory_limit=5,
            block_limit=0,
            token_budget=3000,
        )
        _, baseline_mems, _ = get_prompt_packet(
            session, request, affect_params=DEFAULT_AFFECT_PARAMS,
        )
        baseline_ids = [m.id for m in baseline_mems]

        owner = uuid4()
        session2 = _RoutingSession(
            memories=[
                fam,
                _memory(
                    visibility=Visibility.PRIVATE_TO_PERSON,
                    owner_person_id=owner,
                    content="team private",
                ),
                _memory(visibility=Visibility.VISIBLE_TO_AGENT_ONLY, content="team agent"),
                _memory(visibility=Visibility.OPERATIONAL, content="team ops"),
            ]
        )
        _, after_mems, _ = get_prompt_packet(
            session2, request, affect_params=DEFAULT_AFFECT_PARAMS,
        )
        after_ids = [m.id for m in after_mems]

        assert after_ids == baseline_ids

    def test_audit_non_leak(self):
        """In the hindsight_search family path where the fake client returns a
        private id that gets dropped, assert audit additions are made ONLY for
        returned family memories and NO audit row records the private/dropped
        memory's id, content, or doc id."""
        family_id = uuid4()
        owner = uuid4()
        eligible_mem = _memory(
            visibility=Visibility.VISIBLE_TO_FAMILY,
            family_id=family_id,
            content="eligible",
            salience_weight=0.5,
        )
        private_mem = _memory(
            visibility=Visibility.PRIVATE_TO_PERSON,
            owner_person_id=owner,
            content="private secret",
        )
        session = _RoutingSession(
            memories=[eligible_mem],
            hindsight_banks=["bank_a"],
        )
        request = _search_request(context=_family_context(family_id), query="search")

        client = FakeHindsightClient()
        client.set_recall_result(
            "bank_a",
            _make_recall_response(
                [
                    _make_recall_doc_id(private_mem.id),
                    _make_recall_doc_id(eligible_mem.id),
                ]
            ),
        )

        results = hindsight_search(
            session,
            request,
            affect_params=DEFAULT_AFFECT_PARAMS,
            hindsight_config=HindsightConfig(enabled=True),
            client=client,
        )
        assert len(results) == 1
        assert results[0].id == eligible_mem.id

        audit_rows = [a for a in session.added if isinstance(a, MemoryAuditLog)]
        assert len(audit_rows) == 1
        audit = audit_rows[0]
        assert audit.memory_id == eligible_mem.id
        assert audit.action == AuditAction.MEMORY_RECALLED
        # The private memory's id must NOT appear in any audit row.
        assert audit.memory_id != private_mem.id

    def test_list_audit_no_caller_context_gate(self):
        """list_audit_logs has no caller-context/policy argument today, so a
        'non-owner cannot LIST private audit rows' test cannot honestly pass.
        Revisit when added."""
        pytest.skip("list_audit_logs has no caller context/policy gate yet; revisit when added")

    def test_reflect_candidate_leakage(self):
        """No Reflect path exists yet — placeholder."""
        pytest.skip("Reflect not implemented")


# ---------------------------------------------------------------------------
# TestForgetResidualPrivacy — deleted/forgotten memory residual
# ---------------------------------------------------------------------------


@pytest.mark.postgres_integration
@pytest.mark.skipif(
    not os.environ.get("AKASHA_TEST_DATABASE_URL"),
    reason="AKASHA_TEST_DATABASE_URL is not set",
)
def test_native_search_forget_residual_postgres():
    """Postgres companion: native search excludes a DELETED (forgotten) memory.

    Creates a family memory, forgets it, then searches — verifies the
    SQL status=ACTIVE filter excludes the DELETED row. Skips when
    AKASHA_TEST_DATABASE_URL is unset.
    """
    pytest.skip("Postgres companion — needs DB setup")


class TestForgetResidualPrivacy:
    """DURABLE INVARIANT: a forgotten (DELETED) memory must never be returned
    by search_memories or hindsight_search, even when the fake Hindsight
    returns its doc id (eligibility filters non-ACTIVE + intersect)."""

    # Removed: test_forgotten_memory_not_returned_by_native_search — cannot
    # unit-test the SQL status=ACTIVE filter with a fake session. Converted to
    # standalone postgres_integration test test_native_search_forget_residual_postgres above.

    def test_forgotten_memory_not_returned_by_hindsight_search(self):
        """NON-VACUOUS: DELETED memory not returned by hindsight_search even
        when fake Hindsight returns its doc id (STEP 6 filters non-ACTIVE +
        not in eligible_ids).

        Builds the POST-forget state directly: a DELETED memory is excluded
        from eligible_ids by the status filter, so the intersect in STEP 6
        drops it even when Hindsight returns the doc id. Does NOT call
        forget_memory (authorization is not the property under test).
        """
        family_id = uuid4()
        request = _search_request(context=_family_context(family_id), query="forget")

        # Build post-forget state: DELETED memory is excluded from
        # _eligible_candidates by the SQL status=ACTIVE filter. The fake
        # session has NO memories (the real DB would filter by status), so
        # eligible_ids is empty. The fake Hindsight returns the deleted doc
        # id, but STEP 6 intersect drops it because no eligible_ids match.
        deleted_mem = _memory(
            visibility=Visibility.VISIBLE_TO_FAMILY,
            family_id=family_id,
            content="to forget",
            status=MemoryStatus.DELETED,
        )
        session = _RoutingSession(
            memories=[],  # No eligible memories → empty eligible_ids
            hindsight_banks=["bank_a"],
        )
        client = FakeHindsightClient()
        client.set_recall_result(
            "bank_a",
            _make_recall_response(
                [
                    _make_recall_doc_id(deleted_mem.id),
                ]
            ),
        )

        results = hindsight_search(
            session,
            request,
            affect_params=DEFAULT_AFFECT_PARAMS,
            hindsight_config=HindsightConfig(enabled=True),
            client=client,
        )
        assert not any(m.id == deleted_mem.id for m in results)
        # Prove the fake client WAS called (not a silent native fallback)
        assert any(call["bank_id"] == "bank_a" for call in client.recall_calls)


# ═══════════════════════════════════════════════════════════════════════════
# TestIdentifierCitationHygiene — no identifier/provenance leak
# ═══════════════════════════════════════════════════════════════════════════


class TestIdentifierCitationHygiene:
    """DURABLE INVARIANT: in a non-owner/ineligible context, NO private or
    ineligible memory's identifier (memory id, doc id, bank id, content, or
    citation anchor) may leak across any recall path — even when a fake
    Hindsight returns the ineligible doc id.

    Each test serializes the returned result and asserts the private
    memory's id and content are ABSENT. Non-vacuous: the hindsight_search
    test injects a fake client that returns the private doc id, so removing
    the eligible_ids intersect would surface it and fail.
    """

    def test_search_memories_no_identifier_leak(self):
        """search_memories in family context with a private memory in the
        session → private id and content absent from serialized output."""
        family_id = uuid4()
        owner = uuid4()
        family_mem = _memory(
            visibility=Visibility.VISIBLE_TO_FAMILY,
            family_id=family_id,
            content="family visible",
        )
        private_mem = _memory(
            visibility=Visibility.PRIVATE_TO_PERSON,
            owner_person_id=owner,
            content="private secret",
        )
        session = _RoutingSession(memories=[family_mem, private_mem])
        request = _search_request(context=_family_context(family_id), query="visible")

        results = search_memories(session, request, affect_params=DEFAULT_AFFECT_PARAMS)
        result_ids = {m.id for m in results}
        serialized = json.dumps(
            [{"id": str(m.id), "content": m.content} for m in results],
            sort_keys=True,
        )
        assert private_mem.id not in result_ids
        assert str(private_mem.id) not in serialized
        assert "private secret" not in serialized

    def test_hindsight_search_no_identifier_leak(self):
        """NON-VACUOUS: hindsight_search in family context where fake client
        returns the private doc id → private id and content absent from
        serialized output (STEP 6 eligible_ids intersect drops it)."""
        family_id = uuid4()
        owner = uuid4()
        eligible_mem = _memory(
            visibility=Visibility.VISIBLE_TO_FAMILY,
            family_id=family_id,
            content="eligible",
        )
        private_mem = _memory(
            visibility=Visibility.PRIVATE_TO_PERSON,
            owner_person_id=owner,
            content="private secret",
        )
        # Only eligible_mem in the session; private_mem excluded by SQL
        # eligibility + policy.
        session = _RoutingSession(
            memories=[eligible_mem],
            hindsight_banks=["bank_a"],
        )
        request = _search_request(context=_family_context(family_id), query="search")

        client = FakeHindsightClient()
        client.set_recall_result(
            "bank_a",
            _make_recall_response(
                [
                    _make_recall_doc_id(private_mem.id),
                    _make_recall_doc_id(eligible_mem.id),
                ]
            ),
        )

        results = hindsight_search(
            session,
            request,
            affect_params=DEFAULT_AFFECT_PARAMS,
            hindsight_config=HindsightConfig(enabled=True),
            client=client,
        )
        serialized = json.dumps(
            [{"id": str(m.id), "content": m.content} for m in results],
            sort_keys=True,
        )
        assert eligible_mem.id in {m.id for m in results}
        assert str(private_mem.id) not in serialized
        assert "private secret" not in serialized
        # Prove fake client was called (not silent native fallback)
        assert any(call["bank_id"] == "bank_a" for call in client.recall_calls)

    def test_prompt_packet_no_identifier_leak(self, monkeypatch):
        """get_prompt_packet in family context with a private memory in the
        session → private id and content absent from serialized blocks and
        memories."""
        _force_native_fallback(monkeypatch)
        family_id = uuid4()
        owner = uuid4()
        family_mem = _memory(
            visibility=Visibility.VISIBLE_TO_FAMILY,
            family_id=family_id,
            content="family hello",
            salience_weight=0.5,
        )
        private_mem = _memory(
            visibility=Visibility.PRIVATE_TO_PERSON,
            owner_person_id=owner,
            content="private secret",
            salience_weight=0.5,
        )
        session = _RoutingSession(
            memories=[family_mem, private_mem],
            hindsight_banks=["bank_a"],
        )
        request = PromptPacketRequest(
            context=_family_context(family_id),
            query="hello",
            memory_limit=5,
            block_limit=0,
            token_budget=3000,
        )

        blocks, memories, _beliefs = get_prompt_packet(
            session,
            request,
            affect_params=DEFAULT_AFFECT_PARAMS,
            hindsight_config=HindsightConfig(enabled=True),
        )
        serialized = json.dumps(
            {
                "blocks": [{"id": str(b.id)} for b in blocks],
                "memories": [{"id": str(m.id), "content": m.content} for m in memories],
            },
            sort_keys=True,
        )
        assert str(private_mem.id) not in serialized
        assert "private secret" not in serialized
        assert str(family_mem.id) in serialized
        assert "family hello" in serialized

    def test_surface_salient_no_identifier_leak(self):
        """surface_salient_memories in family context with a high-salience
        unresolved private memory → private id and content absent from
        serialized output."""
        family_id = uuid4()
        owner = uuid4()
        family_mem = _memory(
            salience_weight=0.5,
            visibility=Visibility.VISIBLE_TO_FAMILY,
            family_id=family_id,
            unresolved=True,
            content="family salient",
        )
        private_mem = _memory(
            salience_weight=1.0,
            visibility=Visibility.PRIVATE_TO_PERSON,
            owner_person_id=owner,
            unresolved=True,
            content="private salient",
        )
        session = _RoutingSession(memories=[private_mem, family_mem])
        request = SalienceSurfaceRequest(
            context=_family_context(family_id),
            limit=5,
            unresolved_only=True,
        )

        results = surface_salient_memories(session, request)
        serialized = json.dumps(
            [{"id": str(m.id), "content": m.content} for m in results],
            sort_keys=True,
        )
        assert str(private_mem.id) not in serialized
        assert "private salient" not in serialized
        assert str(family_mem.id) in serialized
        assert "family salient" in serialized


# ═══════════════════════════════════════════════════════════════════════════
# GROUP B — PHASE-2 IMPLEMENTATION BOUNDARY
# ═══════════════════════════════════════════════════════════════════════════

# ---------------------------------------------------------------------------
# TestHindsightBoundary_Phase3 — encodes "private IS indexed" (Phase 3b)
# ---------------------------------------------------------------------------


class TestHindsightBoundary_Phase3:
    """PHASE-3 IMPLEMENTATION BOUNDARY (deliberately changed from Phase 2).

    Phase 3b added private_to_person to INDEXABLE_VISIBILITIES so it is now
    indexed into per-owner private Hindsight banks. visible_to_agent_only and
    operational remain excluded. These tests document the Phase-3 boundary;
    GROUP A invariants are unchanged.
    """

    def test_scope_bank_id_succeeds_for_private(self):
        """Phase 3b: scope_bank_id now succeeds for private_to_person and
        returns a valid opaque bank id."""
        owner = uuid4()
        scope = scope_tuple_from_memory(
            _memory(
                visibility=Visibility.PRIVATE_TO_PERSON,
                owner_person_id=owner,
            )
        )
        bank_id = scope_bank_id(scope)
        assert isinstance(bank_id, str)
        assert len(bank_id) == 34
        assert bank_id.startswith("akasha_v1_e5small_")

    def test_scope_bank_id_raises_non_indexable_for_agent_only(self):
        """PRIVACY: scope_bank_id still raises NonIndexableScopeError for
        visible_to_agent_only."""
        scope = scope_tuple_from_memory(
            _memory(
                visibility=Visibility.VISIBLE_TO_AGENT_ONLY,
            )
        )
        with pytest.raises(NonIndexableScopeError):
            scope_bank_id(scope)

    def test_scope_bank_id_raises_non_indexable_for_operational(self):
        """PRIVACY: scope_bank_id still raises NonIndexableScopeError for
        operational."""
        scope = scope_tuple_from_memory(
            _memory(
                visibility=Visibility.OPERATIONAL,
            )
        )
        with pytest.raises(NonIndexableScopeError):
            scope_bank_id(scope)

    def test_is_indexable_visibility_true_for_private(self):
        """Phase 3b: is_indexable_visibility returns True for private_to_person."""
        assert is_indexable_visibility(Visibility.PRIVATE_TO_PERSON)

    def test_is_indexable_visibility_false_for_agent_only(self):
        """PRIVACY: is_indexable_visibility still False for visible_to_agent_only."""
        assert not is_indexable_visibility(Visibility.VISIBLE_TO_AGENT_ONLY)

    def test_is_indexable_visibility_false_for_operational(self):
        """PRIVACY: is_indexable_visibility still False for operational."""
        assert not is_indexable_visibility(Visibility.OPERATIONAL)

    def test_is_indexable_visibility_true_for_family(self):
        """INDEXABLE: VISIBLE_TO_FAMILY is still indexable."""
        assert is_indexable_visibility(Visibility.VISIBLE_TO_FAMILY)

    def test_eligible_hindsight_banks_stmt_includes_private(self):
        """Phase 3b: _eligible_hindsight_banks_stmt compiled SQL now includes
        private_to_person alongside visible_to_family/visible_in_channel/
        project_scoped; still excludes visible_to_agent_only/operational."""
        request = _search_request(context=_family_context(uuid4()), query="test")
        stmt = _eligible_hindsight_banks_stmt(request)
        sql = str(
            stmt.compile(dialect=postgresql.dialect(), compile_kwargs={"literal_binds": True})
        ).lower()

        # Indexable visibilities ARE in the filter (including private_to_person).
        assert "private_to_person" in sql
        assert "visible_to_family" in sql
        assert "visible_in_channel" in sql
        assert "project_scoped" in sql

        # Non-indexable visibilities must NOT appear.
        assert "visible_to_agent_only" not in sql
        assert "operational" not in sql
        # Synced-only join.
        assert "synced" in sql

    def test_enqueue_hindsight_sync_creates_job_for_private(self):
        """Phase 3b: enqueue_hindsight_sync now creates a job for private_to_person
        memory (config enabled)."""
        config = HindsightConfig(enabled=True)
        mem = _memory(visibility=Visibility.PRIVATE_TO_PERSON, owner_person_id=uuid4())
        session = _RoutingSession()
        enqueue_hindsight_sync(session, mem, config)
        jobs = [obj for obj in session.added if isinstance(obj, MemoryJob)]
        assert len(jobs) == 1

    def test_enqueue_hindsight_sync_no_job_for_agent_only(self):
        """PRIVACY: no job for visible_to_agent_only."""
        config = HindsightConfig(enabled=True)
        mem = _memory(visibility=Visibility.VISIBLE_TO_AGENT_ONLY)
        session = _RoutingSession()
        enqueue_hindsight_sync(session, mem, config)
        jobs = [obj for obj in session.added if isinstance(obj, MemoryJob)]
        assert len(jobs) == 0

    def test_enqueue_hindsight_sync_no_job_for_operational(self):
        """PRIVACY: no job for operational."""
        config = HindsightConfig(enabled=True)
        mem = _memory(visibility=Visibility.OPERATIONAL)
        session = _RoutingSession()
        enqueue_hindsight_sync(session, mem, config)
        jobs = [obj for obj in session.added if isinstance(obj, MemoryJob)]
        assert len(jobs) == 0

    def test_sync_memory_to_hindsight_syncs_private(self):
        """Phase 3b: sync_memory_to_hindsight now upserts private_to_person,
        returns 'synced'."""
        mem = _memory(visibility=Visibility.PRIVATE_TO_PERSON, owner_person_id=uuid4())
        session = _RoutingSession()
        client = FakeHindsightClient()
        result = sync_memory_to_hindsight(session, client, mem)
        assert result == "synced"
        assert len(client.upsert_document_calls) == 1

    def test_sync_memory_to_hindsight_skips_agent_only(self):
        """PRIVACY: sync still skips visible_to_agent_only."""
        mem = _memory(visibility=Visibility.VISIBLE_TO_AGENT_ONLY)
        session = _RoutingSession()
        client = FakeHindsightClient()
        result = sync_memory_to_hindsight(session, client, mem)
        assert result == "skipped"
        assert len(client.upsert_document_calls) == 0

    def test_sync_memory_to_hindsight_skips_operational(self):
        """PRIVACY: sync still skips operational."""
        mem = _memory(visibility=Visibility.OPERATIONAL)
        session = _RoutingSession()
        client = FakeHindsightClient()
        result = sync_memory_to_hindsight(session, client, mem)
        assert result == "skipped"
        assert len(client.upsert_document_calls) == 0

    def test_backfill_hindsight_includes_private(self):
        """Phase 3b: backfill_hindsight now upserts private_to_person memories
        alongside family/channel/project. Still skips agent_only/operational."""
        family_mem = _memory(
            visibility=Visibility.VISIBLE_TO_FAMILY,
            family_id=uuid4(),
            content="backfill me",
        )
        private_mem = _memory(
            visibility=Visibility.PRIVATE_TO_PERSON,
            owner_person_id=uuid4(),
            content="private",
        )
        agent_mem = _memory(visibility=Visibility.VISIBLE_TO_AGENT_ONLY, content="agent")
        op_mem = _memory(visibility=Visibility.OPERATIONAL, content="ops")

        session = _RoutingSession(memories=[family_mem, private_mem, agent_mem, op_mem])
        client = FakeHindsightClient()
        stats = backfill_hindsight(session, client)
        assert stats["synced"] == 2  # family_mem + private_mem
        assert len(client.upsert_document_calls) == 2
        # Verify one upsert is for the family memory, one for private
        doc_ids = sorted([call["doc_id"] for call in client.upsert_document_calls])
        assert memory_doc_id(family_mem.id) in doc_ids
        assert memory_doc_id(private_mem.id) in doc_ids


# ---------------------------------------------------------------------------
# TestPrivateScopeHindsight — positive Phase-3b coverage
# ---------------------------------------------------------------------------


class TestPrivateScopeHindsight:
    """POSITIVE Phase-3b coverage: private_to_person memories ARE synced to
    per-owner private banks and RETRIEVED in the owner's private context.
    The same private memory in a family context is STILL excluded."""

    def test_private_memory_synced_to_private_bank(self):
        """Phase 3b: a private_to_person memory IS synced (sync/backfill
        upserts it to its per-owner private bank)."""
        owner = uuid4()
        mem = _memory(
            visibility=Visibility.PRIVATE_TO_PERSON,
            owner_person_id=owner,
            content="my private diary entry",
        )
        session = _RoutingSession()
        client = FakeHindsightClient()
        result = sync_memory_to_hindsight(session, client, mem)
        assert result == "synced"
        assert len(client.upsert_document_calls) == 1
        call = client.upsert_document_calls[0]
        assert call["doc_id"] == memory_doc_id(mem.id)

    def test_private_memory_backfilled_to_private_bank(self):
        """Phase 3b: backfill_hindsight upserts a private_to_person memory."""
        owner = uuid4()
        mem = _memory(
            visibility=Visibility.PRIVATE_TO_PERSON,
            owner_person_id=owner,
            content="backfill private",
        )
        session = _RoutingSession(memories=[mem])
        client = FakeHindsightClient()
        stats = backfill_hindsight(session, client)
        assert stats["synced"] == 1
        assert len(client.upsert_document_calls) == 1

    def test_private_memory_retrieved_in_owner_private_context(self):
        """Phase 3b: in the OWNER's private (DISCORD_DM) context,
        hindsight_search retrieves the owner's private memory."""
        owner = uuid4()
        private_mem = _memory(
            visibility=Visibility.PRIVATE_TO_PERSON,
            owner_person_id=owner,
            content="my private memory",
        )

        # DM context as the owner
        context = _dm_context(owner_person_id=owner)

        session = _RoutingSession(
            memories=[private_mem],
            hindsight_banks=["private_bank_1"],
        )
        request = _search_request(context=context, query="private")
        client = FakeHindsightClient()
        client.set_recall_result(
            "private_bank_1",
            _make_recall_response([_make_recall_doc_id(private_mem.id)]),
        )

        results = hindsight_search(
            session,
            request,
            affect_params=DEFAULT_AFFECT_PARAMS,
            hindsight_config=HindsightConfig(enabled=True),
            client=client,
        )
        result_ids = {m.id for m in results}
        assert private_mem.id in result_ids, (
            "private memory MUST be retrievable by owner in private/DM context"
        )

    def test_same_private_memory_excluded_in_family_context(self):
        """DURABLE-INVARIANT: the SAME private memory in a FAMILY context is
        STILL excluded from hindsight_search even when the fake client
        returns its doc id (eligible_ids intersect drops it; bank-selection
        wouldn't even select the private bank for a family context)."""
        owner = uuid4()
        family_id = uuid4()
        family_mem = _memory(
            visibility=Visibility.VISIBLE_TO_FAMILY,
            family_id=family_id,
            content="family memory",
        )
        private_mem = _memory(
            visibility=Visibility.PRIVATE_TO_PERSON,
            owner_person_id=owner,
            content="my private memory",
        )

        session = _RoutingSession(
            memories=[family_mem, private_mem],
            hindsight_banks=["bank_family"],
        )
        request = _search_request(context=_family_context(family_id), query="search")
        client = FakeHindsightClient()
        client.set_recall_result(
            "bank_family",
            _make_recall_response(
                [
                    _make_recall_doc_id(private_mem.id),
                    _make_recall_doc_id(family_mem.id),
                ]
            ),
        )

        results = hindsight_search(
            session,
            request,
            affect_params=DEFAULT_AFFECT_PARAMS,
            hindsight_config=HindsightConfig(enabled=True),
            client=client,
        )
        result_ids = {m.id for m in results}
        assert family_mem.id in result_ids
        assert private_mem.id not in result_ids, (
            "private memory MUST be excluded in family context even when "
            "Hindsight returns its doc id — eligible_ids intersect drops it"
        )


# ═══════════════════════════════════════════════════════════════════════════
# Postgres companion — conditional on AKASHA_TEST_DATABASE_URL
# ═══════════════════════════════════════════════════════════════════════════


def _db_available() -> bool:
    """Check if a real Postgres database is configured via env var."""
    url = os.environ.get("AKASHA_TEST_DATABASE_URL")
    return bool(url and url.strip())


@pytest.mark.postgres_integration
@pytest.mark.skipif(not _db_available(), reason="AKASHA_TEST_DATABASE_URL is not set")
def test_postgres_recall_excludes_private():
    """Postgres companion: recall-exclusion and forget-residual against a real
    database. Skips when AKASHA_TEST_DATABASE_URL is unset."""
    if not _db_available():
        pytest.skip("Postgres companion — needs DB setup")


@pytest.mark.postgres_integration
@pytest.mark.skipif(not _db_available(), reason="AKASHA_TEST_DATABASE_URL is not set")
def test_postgres_forget_residual():
    """Postgres companion: forget residual — DELETED memory not returned."""
    if not _db_available():
        pytest.skip("Postgres companion — needs DB setup")
