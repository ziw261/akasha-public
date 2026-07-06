from uuid import uuid4

import pytest
from pydantic import ValidationError

from akasha.enums import MemoryType, Visibility
from akasha.migrator import migration_paths
from akasha.models import Memory, PersonaMood, PersonaMoodEvidence
from akasha.schemas import MemoryCreate


def _memory_create(**overrides):
    base = dict(
        owner_person_id=uuid4(),
        memory_type=MemoryType.PREFERENCE,
        content="prefers concise replies",
        visibility=Visibility.PRIVATE_TO_PERSON,
    )
    base.update(overrides)
    return MemoryCreate(**base)


def test_memory_create_accepts_valid_affect_values():
    payload = _memory_create(
        valence=-0.5,
        arousal=0.8,
        dominance=0.2,
        salience_weight=0.7,
        unresolved=True,
    )
    assert payload.valence == -0.5
    assert payload.arousal == 0.8
    assert payload.dominance == 0.2
    assert payload.salience_weight == 0.7
    assert payload.unresolved is True


def test_memory_create_affect_defaults():
    payload = _memory_create()
    assert payload.valence is None
    assert payload.arousal is None
    assert payload.dominance is None
    assert payload.salience_weight == 0.0
    assert payload.unresolved is False
    assert payload.last_reinforced_at is None


@pytest.mark.parametrize(
    "overrides",
    [
        {"valence": 1.5},
        {"valence": -1.5},
        {"arousal": -0.1},
        {"arousal": 1.1},
        {"dominance": 1.2},
        {"salience_weight": 2.0},
        {"salience_weight": -0.1},
    ],
)
def test_memory_create_rejects_out_of_range_affect(overrides):
    with pytest.raises(ValidationError):
        _memory_create(**overrides)


def test_memory_model_exposes_affect_columns():
    for column in (
        "valence",
        "arousal",
        "dominance",
        "salience_weight",
        "unresolved",
        "last_reinforced_at",
    ):
        assert hasattr(Memory, column)


def test_persona_mood_models_expose_columns():
    mood = PersonaMood(
        persona="nanami",
        visibility=Visibility.VISIBLE_TO_FAMILY,
        valence=0.2,
        baseline=0.0,
    )
    assert mood.persona == "nanami"
    assert mood.valence == 0.2
    for column in (
        "subject_person_id",
        "owner_person_id",
        "family_id",
        "context_id",
        "project_ref",
        "platform",
        "surface_context",
        "arousal",
        "dominance",
        "last_updated_at",
        "version",
    ):
        assert hasattr(PersonaMood, column)

    evidence = PersonaMoodEvidence(
        persona_mood_id=uuid4(),
        source_memory_id=uuid4(),
        valence_delta=0.1,
    )
    assert evidence.valence_delta == 0.1


def test_affect_migration_present_and_ordering():
    names = sorted(path.name for path in migration_paths())
    assert "0005_affect.sql" in names
    # Migrations must be contiguously numbered from 0001 (no gaps/dupes) so they
    # apply in a deterministic order. Robust to new migrations being added later.
    numbers = [int(name.split("_", 1)[0]) for name in names]
    assert numbers == list(range(1, len(numbers) + 1))
