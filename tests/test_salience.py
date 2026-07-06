from datetime import timedelta
from uuid import uuid4

from akasha.enums import MemoryType, SourceKind, Visibility
from akasha.models import Memory, now_utc
from akasha.service import (
    DEFAULT_AFFECT_PARAMS,
    AffectParams,
    _apply_affect_reweight,
    read_time_salience,
)


def _memory(
    *,
    salience_weight=0.0,
    valence=None,
    arousal=None,
    last_reinforced_at=None,
    created_at=None,
    content="memory",
) -> Memory:
    memory = Memory(
        id=uuid4(),
        owner_person_id=uuid4(),
        memory_type=MemoryType.PREFERENCE,
        visibility=Visibility.PRIVATE_TO_PERSON,
        source=SourceKind.ASSERTED,
        content=content,
        salience_weight=salience_weight,
        valence=valence,
        arousal=arousal,
        last_reinforced_at=last_reinforced_at,
    )
    memory.created_at = created_at
    return memory


def test_salience_zero_weight_is_zero():
    now = now_utc()
    assert read_time_salience(_memory(salience_weight=0.0), now) == 0.0


def test_salience_no_elapsed_returns_weight():
    now = now_utc()
    memory = _memory(salience_weight=0.8, last_reinforced_at=now)
    assert read_time_salience(memory, now) == 0.8


def test_salience_decays_over_time():
    now = now_utc()
    params = DEFAULT_AFFECT_PARAMS
    fresh = _memory(salience_weight=1.0, last_reinforced_at=now - timedelta(days=1))
    old = _memory(salience_weight=1.0, last_reinforced_at=now - timedelta(days=30))
    fresh_score = read_time_salience(fresh, now, params)
    old_score = read_time_salience(old, now, params)
    assert 0.0 < old_score < fresh_score < 1.0


def test_high_emotion_decays_slower():
    now = now_utc()
    reinforced = now - timedelta(days=14)
    calm = _memory(salience_weight=1.0, last_reinforced_at=reinforced, valence=0.0, arousal=0.0)
    charged = _memory(salience_weight=1.0, last_reinforced_at=reinforced, valence=-0.9, arousal=0.9)
    assert read_time_salience(charged, now) > read_time_salience(calm, now)


def test_salience_falls_back_to_created_at():
    now = now_utc()
    memory = _memory(salience_weight=1.0, created_at=now - timedelta(days=7))
    score = read_time_salience(memory, now)
    assert 0.0 < score < 1.0


def test_salience_bounds():
    now = now_utc()
    memory = _memory(salience_weight=1.0, last_reinforced_at=now - timedelta(days=365))
    score = read_time_salience(memory, now)
    assert 0.0 <= score <= 1.0


def test_reweight_is_stable_when_no_affect():
    now = now_utc()
    memories = [_memory(content=str(i)) for i in range(5)]
    out = _apply_affect_reweight(memories, now, DEFAULT_AFFECT_PARAMS)
    assert [m.content for m in out] == [m.content for m in memories]


def test_reweight_promotes_salient_within_cap():
    now = now_utc()
    # 5 items "0".."4"; the bottom one ("4") is highly salient. The cap cannot lift
    # it past the whole list, but it should move up at least past its neighbour "3".
    items = [_memory(content=str(i)) for i in range(4)]
    items.append(_memory(content="4", salience_weight=1.0, last_reinforced_at=now))
    out = [m.content for m in _apply_affect_reweight(items, now, DEFAULT_AFFECT_PARAMS)]
    assert out.index("4") < out.index("3")  # promoted at least one position
    assert out[0] == "0"  # but the cap keeps the top item on top


def test_reweight_cannot_exceed_cap():
    now = now_utc()
    # With a tiny cap, a strongly salient item still cannot overtake a far-higher
    # ranked item because the affect adjustment is clamped.
    params = AffectParams(reweight_cap=0.01, salience_weight=10.0)
    items = [_memory(content=str(i)) for i in range(10)]
    items[9] = _memory(content="salient", salience_weight=1.0, last_reinforced_at=now)
    out = _apply_affect_reweight(items, now, params)
    # relevance gap between rank 0 (1.0) and rank 9 (0.0) is 1.0, far exceeding the
    # 0.01 cap, so the salient item at the bottom cannot reach the top.
    assert out[0].content == "0"


def test_reweight_preserves_membership():
    now = now_utc()
    items = [
        _memory(content="a", salience_weight=1.0, last_reinforced_at=now),
        _memory(content="b", salience_weight=0.0),
        _memory(content="c", salience_weight=0.5, last_reinforced_at=now),
    ]
    out = _apply_affect_reweight(items, now, DEFAULT_AFFECT_PARAMS)
    assert {m.content for m in out} == {"a", "b", "c"}
    assert len(out) == 3


def test_reweight_is_deterministic():
    now = now_utc()
    items = [
        _memory(content="a", salience_weight=0.5, last_reinforced_at=now),
        _memory(content="b", salience_weight=0.5, last_reinforced_at=now),
        _memory(content="c", salience_weight=0.5, last_reinforced_at=now),
    ]
    first = [m.content for m in _apply_affect_reweight(items, now, DEFAULT_AFFECT_PARAMS)]
    second = [m.content for m in _apply_affect_reweight(items, now, DEFAULT_AFFECT_PARAMS)]
    assert first == second


def test_affect_params_from_settings():
    from akasha.settings import Settings

    params = AffectParams.from_settings(Settings())
    assert params.reweight_cap == 0.25
    assert params.salience_halflife_seconds == 604800.0
