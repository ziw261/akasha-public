from datetime import timedelta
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
from akasha.models import Memory, PersonaMood, now_utc
from akasha.schemas import ContextEnvelope
from akasha.service import (
    DEFAULT_AFFECT_PARAMS,
    AffectParams,
    _build_mood_congruence,
    _mood_scope_key,
    read_time_mood_valence,
)


class _FakeScalarResult:
    def __init__(self, rows):
        self._rows = rows

    def all(self):
        return self._rows


class _FakeSession:
    """Minimal stand-in: returns the given persona_mood rows for any select()."""

    def __init__(self, rows):
        self._rows = rows

    def scalars(self, *_args, **_kwargs):
        return _FakeScalarResult(self._rows)


def _context(persona=Persona.NANAMI):
    return ContextEnvelope(
        caller_agent=CallerAgent.HERMES,
        persona=persona,
        platform=Platform.DISCORD,
        surface_context=SurfaceContext.FAMILY_CHANNEL,
        context_id="fam-1",
        purpose=Purpose.CHAT,
    )


def _mood(*, valence=0.5, baseline=0.0, last_updated_at=None, **scope) -> PersonaMood:
    row = PersonaMood(
        persona=scope.get("persona", "nanami"),
        subject_person_id=scope.get("subject_person_id"),
        visibility=scope.get("visibility", Visibility.VISIBLE_TO_FAMILY),
        owner_person_id=scope.get("owner_person_id"),
        family_id=scope.get("family_id"),
        context_id=scope.get("context_id"),
        project_ref=scope.get("project_ref"),
        platform=scope.get("platform"),
        valence=valence,
        baseline=baseline,
        last_updated_at=last_updated_at or now_utc(),
    )
    return row


def test_mood_no_elapsed_returns_valence():
    now = now_utc()
    assert read_time_mood_valence(_mood(valence=0.6, last_updated_at=now), now) == 0.6


def test_mood_decays_toward_baseline():
    now = now_utc()
    fresh = _mood(valence=1.0, baseline=0.0, last_updated_at=now - timedelta(hours=1))
    old = _mood(valence=1.0, baseline=0.0, last_updated_at=now - timedelta(days=10))
    fresh_v = read_time_mood_valence(fresh, now)
    old_v = read_time_mood_valence(old, now)
    assert 0.0 <= old_v < fresh_v <= 1.0


def test_mood_decays_toward_nonzero_baseline():
    now = now_utc()
    mood = _mood(valence=1.0, baseline=0.3, last_updated_at=now - timedelta(days=30))
    # After many half-lives the decayed value approaches the baseline, not zero.
    assert abs(read_time_mood_valence(mood, now) - 0.3) < 0.05


def test_mood_bounds():
    now = now_utc()
    mood = _mood(valence=-1.0, baseline=0.0, last_updated_at=now - timedelta(days=3))
    value = read_time_mood_valence(mood, now)
    assert -1.0 <= value <= 1.0


def _memory(*, valence, visibility, owner_person_id=None, family_id=None, context_id=None,
            project_ref=None, platform=None) -> Memory:
    return Memory(
        id=uuid4(),
        owner_person_id=owner_person_id,
        family_id=family_id,
        platform=platform,
        memory_type=MemoryType.PREFERENCE,
        visibility=visibility,
        source=SourceKind.ASSERTED,
        content="m",
        valence=valence,
        context_id=context_id,
        project_ref=project_ref,
    )


def test_mood_scope_key_distinguishes_visibility():
    owner = uuid4()
    private_key = _mood_scope_key(
        owner, Visibility.PRIVATE_TO_PERSON, owner, None, None, None, None
    )
    family_key = _mood_scope_key(
        owner, Visibility.VISIBLE_TO_FAMILY, owner, None, None, None, None
    )
    assert private_key != family_key


def test_mood_congruence_matches_only_same_scope():
    # A persona_mood index keyed by scope must NOT apply a private-scope mood to a
    # family-visible candidate. We exercise the exact-key matching used by
    # _build_mood_congruence via _mood_scope_key directly.
    owner = uuid4()
    family = uuid4()

    def key_for(memory):
        return _mood_scope_key(
            memory.owner_person_id,
            memory.visibility,
            memory.owner_person_id,
            memory.family_id,
            memory.context_id,
            memory.project_ref,
            memory.platform,
        )

    private_mem = _memory(
        valence=0.8, visibility=Visibility.PRIVATE_TO_PERSON, owner_person_id=owner
    )
    family_mem = _memory(
        valence=0.8, visibility=Visibility.VISIBLE_TO_FAMILY, family_id=family
    )
    # A mood row built from the private memory's scope can never key-match the
    # family memory, so it cannot perturb family-context ordering.
    assert key_for(private_mem) != key_for(family_mem)


def test_affect_params_mood_fields_from_settings():
    from akasha.settings import Settings

    params = AffectParams.from_settings(Settings())
    assert params.mood_halflife_seconds == 86400.0
    assert params.mood_weight == 0.5


def test_zero_halflife_returns_baseline():
    now = now_utc()
    params = AffectParams(mood_halflife_seconds=0.0001)
    mood = _mood(valence=1.0, baseline=0.2, last_updated_at=now - timedelta(days=5))
    # Effectively fully decayed to baseline.
    assert abs(read_time_mood_valence(mood, now, params) - 0.2) < 1e-6


def test_build_mood_congruence_private_does_not_touch_family():
    # A private-scope mood row exists; a family-scope candidate must read mood 0.0
    # because no family-scope mood row exists and the private row is unreachable.
    now = now_utc()
    owner = uuid4()
    family = uuid4()
    private_mood = _mood(
        valence=1.0,
        last_updated_at=now,
        persona="nanami",
        visibility=Visibility.PRIVATE_TO_PERSON,
        subject_person_id=owner,
        owner_person_id=owner,
    )
    session = _FakeSession([private_mood])
    congruence = _build_mood_congruence(session, _context(), now, DEFAULT_AFFECT_PARAMS)

    family_mem = _memory(
        valence=0.8, visibility=Visibility.VISIBLE_TO_FAMILY, family_id=family
    )
    assert congruence(family_mem) == 0.0

    # The same private candidate (matching the private mood scope) does get mood.
    private_mem = _memory(
        valence=0.8, visibility=Visibility.PRIVATE_TO_PERSON, owner_person_id=owner
    )
    assert congruence(private_mem) > 0.0


def test_build_mood_congruence_family_row_applies_to_family_candidate():
    now = now_utc()
    family = uuid4()
    family_mood = _mood(
        valence=1.0,
        last_updated_at=now,
        persona="nanami",
        visibility=Visibility.VISIBLE_TO_FAMILY,
        family_id=family,
    )
    session = _FakeSession([family_mood])
    congruence = _build_mood_congruence(session, _context(), now, DEFAULT_AFFECT_PARAMS)

    positive_mem = _memory(
        valence=0.8, visibility=Visibility.VISIBLE_TO_FAMILY, family_id=family
    )
    negative_mem = _memory(
        valence=-0.8, visibility=Visibility.VISIBLE_TO_FAMILY, family_id=family
    )
    # Mood-congruent (same sign) is positive; incongruent is negative.
    assert congruence(positive_mem) > 0.0
    assert congruence(negative_mem) < 0.0


def test_build_mood_congruence_zero_when_memory_has_no_valence():
    now = now_utc()
    family = uuid4()
    family_mood = _mood(
        valence=1.0, last_updated_at=now, persona="nanami",
        visibility=Visibility.VISIBLE_TO_FAMILY, family_id=family,
    )
    session = _FakeSession([family_mood])
    congruence = _build_mood_congruence(session, _context(), now, DEFAULT_AFFECT_PARAMS)
    no_affect = _memory(valence=None, visibility=Visibility.VISIBLE_TO_FAMILY, family_id=family)
    assert congruence(no_affect) == 0.0
