from uuid import uuid4

from akasha.enums import BeliefState, Polarity
from akasha.migrator import migration_paths
from akasha.models import SentimentBelief, SentimentBeliefEvidence


def test_sentiment_belief_exposes_all_columns():
    """Construct with explicit values and verify column mapping."""
    belief = SentimentBelief(
        subject_person_id=uuid4(),
        object="genmaicha",
        aspect="taste",
        visibility="private_to_person",
        owner_person_id=uuid4(),
        conf_pos=0.6,
        conf_neg=0.3,
        conf_neu=0.1,
        weight=2.0,
        entropy=0.5,
        summary="likes it",
        reason="multiple positive reviews",
        state=BeliefState.ACTIVE,
    )
    assert belief.subject_person_id is not None
    assert belief.object == "genmaicha"
    assert belief.aspect == "taste"
    assert belief.conf_pos == 0.6
    assert belief.conf_neg == 0.3
    assert belief.conf_neu == 0.1
    assert belief.weight == 2.0
    assert belief.entropy == 0.5
    assert belief.summary == "likes it"
    assert belief.reason == "multiple positive reviews"
    assert belief.state == BeliefState.ACTIVE
    for column in (
        "id",
        "subject_person_id",
        "object",
        "aspect",
        "visibility",
        "owner_person_id",
        "family_id",
        "platform",
        "context_id",
        "project_ref",
        "conf_pos",
        "conf_neg",
        "conf_neu",
        "weight",
        "entropy",
        "summary",
        "reason",
        "state",
        "created_at",
        "updated_at",
    ):
        assert hasattr(SentimentBelief, column)


def test_sentiment_belief_minimal_construction():
    """Minimal required fields; optional columns default to None.

    SQL defaults are applied at INSERT time.
    """
    belief = SentimentBelief(
        subject_person_id=uuid4(),
        object="genmaicha",
        visibility="private_to_person",
    )
    assert belief.subject_person_id is not None
    assert belief.object == "genmaicha"
    assert belief.visibility == "private_to_person"
    assert belief.aspect is None
    assert belief.owner_person_id is None
    assert belief.family_id is None
    assert belief.platform is None
    assert belief.context_id is None
    assert belief.project_ref is None


def test_sentiment_belief_evidence_model():
    evidence = SentimentBeliefEvidence(
        belief_id=uuid4(),
        source_memory_id=uuid4(),
        polarity=Polarity.POSITIVE,
        weight=0.8,
    )
    assert evidence.belief_id is not None
    assert evidence.source_memory_id is not None
    assert evidence.polarity == Polarity.POSITIVE
    assert evidence.weight == 0.8
    for column in (
        "id",
        "belief_id",
        "source_memory_id",
        "polarity",
        "weight",
        "created_at",
    ):
        assert hasattr(SentimentBeliefEvidence, column)


def test_belief_state_enum_members():
    assert BeliefState.ACTIVE.value == "active"
    assert BeliefState.STALE.value == "stale"
    assert BeliefState.BELOW_THRESHOLD.value == "below_threshold"
    assert BeliefState.SUPERSEDED.value == "superseded"
    assert len(BeliefState) == 4


def test_polarity_enum_members():
    assert Polarity.POSITIVE.value == "positive"
    assert Polarity.NEGATIVE.value == "negative"
    assert Polarity.NEUTRAL.value == "neutral"
    assert len(Polarity) == 3


def test_sentiment_belief_migration_present_and_ordering():
    names = sorted(path.name for path in migration_paths())
    assert "0007_sentiment_belief.sql" in names
    numbers = [int(name.split("_", 1)[0]) for name in names]
    assert numbers == list(range(1, len(numbers) + 1))
