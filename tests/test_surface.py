from uuid import uuid4

from akasha.enums import (
    CallerAgent,
    MemoryType,
    Persona,
    Platform,
    Purpose,
    SourceKind,
    SurfaceContext,
    Visibility,
)
from akasha.models import Memory, now_utc
from akasha.schemas import ContextEnvelope, SalienceSurfaceRequest
from akasha.service import DEFAULT_AFFECT_PARAMS, _order_by_salience, surface_salient_memories


def _memory(*, salience_weight, visibility, owner_person_id=None, family_id=None,
            unresolved=False, last_reinforced_at=None, content="m") -> Memory:
    now = now_utc()
    memory = Memory(
        id=uuid4(),
        owner_person_id=owner_person_id,
        family_id=family_id,
        memory_type=MemoryType.PREFERENCE,
        visibility=visibility,
        source=SourceKind.ASSERTED,
        content=content,
        salience_weight=salience_weight,
        unresolved=unresolved,
        last_reinforced_at=last_reinforced_at or now,
        access_count=0,
    )
    memory.created_at = now
    return memory


def test_order_by_salience_desc():
    now = now_utc()
    low = _memory(salience_weight=0.2, visibility=Visibility.VISIBLE_TO_FAMILY, content="low")
    high = _memory(salience_weight=0.9, visibility=Visibility.VISIBLE_TO_FAMILY, content="high")
    mid = _memory(salience_weight=0.5, visibility=Visibility.VISIBLE_TO_FAMILY, content="mid")
    ordered = _order_by_salience([low, high, mid], now, DEFAULT_AFFECT_PARAMS)
    assert [m.content for m in ordered] == ["high", "mid", "low"]


def test_order_by_salience_is_stable_for_ties():
    now = now_utc()
    a = _memory(salience_weight=0.5, visibility=Visibility.VISIBLE_TO_FAMILY,
                last_reinforced_at=now, content="a")
    b = _memory(salience_weight=0.5, visibility=Visibility.VISIBLE_TO_FAMILY,
                last_reinforced_at=now, content="b")
    a.created_at = b.created_at = now
    # Equal salience and created_at: order must be structurally deterministic by a
    # unique key (memory id), NOT dependent on candidate/input row order — otherwise
    # repeated DB reads could differ. Feeding both input orders must yield the same
    # result, and the result must match the id-sorted order.
    order_ab = [m.content for m in _order_by_salience([a, b], now, DEFAULT_AFFECT_PARAMS)]
    order_ba = [m.content for m in _order_by_salience([b, a], now, DEFAULT_AFFECT_PARAMS)]
    expected = [m.content for m in sorted([a, b], key=lambda m: str(m.id))]
    assert order_ab == order_ba == expected


class _FakeScalarResult:
    def __init__(self, rows):
        self._rows = rows

    def all(self):
        return self._rows


class _RoutingSession:
    """Routes scalars() by queried entity: Memory rows for the candidate query,
    empty for policy/grant lookups. add() is a no-op sink for audit rows."""

    def __init__(self, memories):
        self.memories = memories
        self.added = []

    def scalars(self, stmt):
        entity = stmt.column_descriptions[0]["entity"]
        if entity is Memory:
            return _FakeScalarResult(self.memories)
        return _FakeScalarResult([])

    def add(self, obj):
        self.added.append(obj)


def _family_context(family_id):
    return ContextEnvelope(
        caller_agent=CallerAgent.HERMES,
        persona=Persona.NANAMI,
        platform=Platform.DISCORD,
        family_id=family_id,
        surface_context=SurfaceContext.FAMILY_CHANNEL,
        context_id="fam-1",
        purpose=Purpose.CHAT,
    )


def test_surface_drops_private_memory_in_family_context():
    family = uuid4()
    owner = uuid4()
    family_mem = _memory(
        salience_weight=0.4, visibility=Visibility.VISIBLE_TO_FAMILY, family_id=family,
        content="family",
    )
    # A highly salient private memory must never surface in a family context.
    private_mem = _memory(
        salience_weight=1.0, visibility=Visibility.PRIVATE_TO_PERSON, owner_person_id=owner,
        unresolved=True, content="private",
    )
    session = _RoutingSession([private_mem, family_mem])
    request = SalienceSurfaceRequest(context=_family_context(family), limit=5)
    results = surface_salient_memories(session, request)
    contents = {m.content for m in results}
    assert "private" not in contents
    assert "family" in contents


def test_surface_unresolved_only_filter():
    family = uuid4()
    resolved_mem = _memory(
        salience_weight=0.9, visibility=Visibility.VISIBLE_TO_FAMILY, family_id=family,
        unresolved=False, content="resolved",
    )
    unresolved_mem = _memory(
        salience_weight=0.3, visibility=Visibility.VISIBLE_TO_FAMILY, family_id=family,
        unresolved=True, content="unresolved",
    )
    session = _RoutingSession([resolved_mem, unresolved_mem])
    request = SalienceSurfaceRequest(
        context=_family_context(family), limit=5, unresolved_only=True
    )
    results = surface_salient_memories(session, request)
    assert [m.content for m in results] == ["unresolved"]


def test_surface_caps_results():
    family = uuid4()
    memories = [
        _memory(salience_weight=0.5, visibility=Visibility.VISIBLE_TO_FAMILY,
                family_id=family, content=str(i))
        for i in range(10)
    ]
    session = _RoutingSession(memories)
    request = SalienceSurfaceRequest(context=_family_context(family), limit=3)
    results = surface_salient_memories(session, request)
    assert len(results) == 3


def test_surface_audits_each_recall():
    family = uuid4()
    memories = [
        _memory(salience_weight=0.5, visibility=Visibility.VISIBLE_TO_FAMILY,
                family_id=family, content=str(i))
        for i in range(2)
    ]
    session = _RoutingSession(memories)
    request = SalienceSurfaceRequest(context=_family_context(family), limit=5)
    surface_salient_memories(session, request)
    # One audit row per surfaced memory.
    assert len(session.added) == 2

