"""Pure computation tests for sentiment-belief derivation (Phase 4 A-slice-2).

No DB, no memory→belief extraction, no recall integration — pure math + logic.
"""

import math
from datetime import timedelta
from uuid import uuid4

import pytest

from akasha.belief import (
    DEFAULT_BELIEF_PARAMS,
    BeliefParams,
    bayesian_confidence,
    belief_entropy,
    belief_state,
    recompute_belief,
    total_weight,
)
from akasha.enums import BeliefState, Polarity, Visibility
from akasha.models import SentimentBelief, now_utc

# ── bayesian_confidence ──────────────────────────────────────────────────────


def test_bayesian_confidence_empty_evidence():
    """Empty evidence → uniform prior → (1/3, 1/3, 1/3)."""
    pos, neg, neu = bayesian_confidence([])
    assert pos == pytest.approx(1 / 3)
    assert neg == pytest.approx(1 / 3)
    assert neu == pytest.approx(1 / 3)


def test_bayesian_confidence_all_positive():
    """All-positive evidence → conf_pos dominates and →1 as weight grows."""
    pos, neg, neu = bayesian_confidence([(Polarity.POSITIVE, 10.0)])
    # prior_alpha=1 → Dirichlet posterior mean = (1+10)/(3+10) ≈ 0.846
    assert pos > 0.8
    assert neg < 0.1
    assert neu < 0.1

    # With very large weight, conf_pos approaches 1.
    pos2, neg2, neu2 = bayesian_confidence([(Polarity.POSITIVE, 100.0)])
    # (1+100)/(3+100) ≈ 0.99
    assert pos2 > 0.98
    assert neg2 < 0.02
    assert neu2 < 0.02
    assert pos2 > pos  # more weight → higher confidence


def test_bayesian_confidence_balanced_pos_neg():
    """Balanced pos/neg → conf_pos ≈ conf_neg, conf_neu small."""
    pos, neg, neu = bayesian_confidence([
        (Polarity.POSITIVE, 5.0),
        (Polarity.NEGATIVE, 5.0),
    ])
    assert pos == pytest.approx(neg, abs=1e-6)
    assert neu < pos


def test_bayesian_confidence_sums_to_one():
    """Output always sums to 1.0 for any evidence."""
    cases = [
        [],
        [(Polarity.POSITIVE, 1.0)],
        [(Polarity.POSITIVE, 3.0), (Polarity.NEGATIVE, 2.0)],
        [(Polarity.POSITIVE, 1.0), (Polarity.NEGATIVE, 2.0), (Polarity.NEUTRAL, 3.0)],
        [(Polarity.NEUTRAL, 100.0)],
    ]
    for ev in cases:
        pos, neg, neu = bayesian_confidence(ev)
        assert abs((pos + neg + neu) - 1.0) < 1e-9


def test_bayesian_confidence_accepts_string_polarity():
    """Accepts plain strings matching Polarity enum values."""
    # With prior_alpha=1 and weight=5: (1+5)/(3+5) = 6/8 = 0.75
    pos, neg, neu = bayesian_confidence([("positive", 5.0)])
    assert pos > 0.7
    assert pos == pytest.approx(0.75)
    pos2, neg2, neu2 = bayesian_confidence([("negative", 5.0)])
    assert neg2 > 0.7
    pos3, neg3, neu3 = bayesian_confidence([("neutral", 5.0)])
    assert neu3 > 0.7


def test_bayesian_confidence_mixed_polarity_types():
    """Mixes enum and string polarity in the same evidence list."""
    ev = [("positive", 3.0), (Polarity.NEGATIVE, 3.0), ("neutral", 1.0)]
    pos, neg, neu = bayesian_confidence(ev)
    assert abs((pos + neg + neu) - 1.0) < 1e-9
    # With symmetric evidence, pos ≈ neg.
    assert pos == pytest.approx(neg, abs=0.05)


# ── belief_entropy ───────────────────────────────────────────────────────────


def test_entropy_uniform():
    """Uniform (1/3, 1/3, 1/3) → normalized entropy = 1.0."""
    assert belief_entropy(1 / 3, 1 / 3, 1 / 3) == pytest.approx(1.0, abs=1e-6)


def test_entropy_point_mass():
    """Point mass (1, 0, 0) → entropy = 0.0."""
    assert belief_entropy(1.0, 0.0, 0.0) == 0.0


def test_entropy_intermediate():
    """Intermediate distributions yield entropy in (0, 1)."""
    e = belief_entropy(0.6, 0.3, 0.1)
    assert 0.0 < e < 1.0


def test_entropy_all_zeros():
    """All zeros → 0.0 (no NaN)."""
    assert belief_entropy(0.0, 0.0, 0.0) == 0.0


def test_entropy_no_nan_on_partial_zeros():
    """No NaN when some categories are zero."""
    e = belief_entropy(0.5, 0.5, 0.0)
    assert not math.isnan(e)
    assert 0.0 < e < 1.0

    e2 = belief_entropy(1.0, 0.0, 0.0)
    assert e2 == 0.0

    e3 = belief_entropy(0.0, 0.0, 1.0)
    assert e3 == 0.0


def test_entropy_clamped():
    """Entropy is clamped to [0, 1] even with edge inputs."""
    # Negative probabilities shouldn't happen but clamp defensively.
    e = belief_entropy(-0.1, 1.1, 0.0)
    assert 0.0 <= e <= 1.0


# ── total_weight ─────────────────────────────────────────────────────────────


def test_total_weight_empty():
    assert total_weight([]) == 0.0


def test_total_weight_single():
    assert total_weight([("positive", 5.0)]) == 5.0


def test_total_weight_multiple():
    assert total_weight([("positive", 2.0), ("negative", 3.0), ("neutral", 1.5)]) == 6.5


def test_total_weight_negative_clamped():
    """Negative weights are clamped to 0."""
    assert total_weight([("positive", -1.0)]) == 0.0


# ── belief_state ─────────────────────────────────────────────────────────────


def test_belief_state_below_threshold():
    """weight < min_weight → BELOW_THRESHOLD."""
    now = now_utc()
    assert belief_state(
        0.0, 0.5, last_evidence_at=now, now=now,
    ) == BeliefState.BELOW_THRESHOLD
    assert belief_state(
        0.5, 0.5, last_evidence_at=now, now=now,
    ) == BeliefState.BELOW_THRESHOLD


def test_belief_state_stale():
    """Old last_evidence_at → STALE."""
    now = now_utc()
    old = now - timedelta(days=200)
    assert belief_state(
        5.0, 0.3, last_evidence_at=old, now=now,
    ) == BeliefState.STALE


def test_belief_state_stale_exact_threshold():
    """Exactly stale_after_days → STALE."""
    now = now_utc()
    old = now - timedelta(days=180)
    assert belief_state(
        5.0, 0.3, last_evidence_at=old, now=now,
    ) == BeliefState.STALE


def test_belief_state_active():
    """Sufficient weight + recent evidence → ACTIVE."""
    now = now_utc()
    assert belief_state(
        5.0, 0.3, last_evidence_at=now, now=now,
    ) == BeliefState.ACTIVE


def test_belief_state_active_no_evidence():
    """No evidence (last_evidence_at=None) → ACTIVE if weight sufficient."""
    now = now_utc()
    assert belief_state(
        5.0, 0.3, last_evidence_at=None, now=now,
    ) == BeliefState.ACTIVE


def test_belief_state_threshold_wins_over_stale():
    """BELOW_THRESHOLD takes priority over STALE."""
    now = now_utc()
    old = now - timedelta(days=365)
    # weight below min, even with very old evidence → BELOW_THRESHOLD, not STALE
    assert belief_state(
        0.5, 0.3, last_evidence_at=old, now=now,
    ) == BeliefState.BELOW_THRESHOLD


def test_belief_state_custom_params():
    """Custom BeliefParams affect the thresholds."""
    now = now_utc()
    params = BeliefParams(min_weight=3.0, stale_after_days=30.0)
    old = now - timedelta(days=60)
    # weight=5.0 >= 3.0 → not below_threshold; days=60 >= 30 → STALE
    assert belief_state(
        5.0, 0.3, last_evidence_at=old, now=now, params=params,
    ) == BeliefState.STALE

    # weight=2.0 < 3.0 → BELOW_THRESHOLD
    assert belief_state(
        2.0, 0.3, last_evidence_at=now, now=now, params=params,
    ) == BeliefState.BELOW_THRESHOLD

    # weight=5.0, recent → ACTIVE
    assert belief_state(
        5.0, 0.3, last_evidence_at=now, now=now, params=params,
    ) == BeliefState.ACTIVE


# ── recompute_belief ─────────────────────────────────────────────────────────


def _make_belief(**overrides) -> SentimentBelief:
    """Helper: construct a bare SentimentBelief for projection testing."""
    defaults = dict(
        id=uuid4(),
        subject_person_id=uuid4(),
        object="test_target",
        visibility=Visibility.PRIVATE_TO_PERSON,
    )
    defaults.update(overrides)
    return SentimentBelief(**defaults)


def test_recompute_belief_updates_fields():
    """recompute_belief sets conf_*, weight, entropy, state correctly."""
    now = now_utc()
    belief = _make_belief()
    evidence = [
        (Polarity.POSITIVE, 3.0, now - timedelta(days=1)),
        (Polarity.POSITIVE, 2.0, now - timedelta(days=2)),
        (Polarity.NEGATIVE, 1.0, now - timedelta(days=3)),
    ]

    recompute_belief(belief, evidence, now=now)

    # Check confidence sums to 1.
    assert abs(belief.conf_pos + belief.conf_neg + belief.conf_neu - 1.0) < 1e-9
    # Positive weight dominates → conf_pos > conf_neg.
    assert belief.conf_pos > belief.conf_neg
    # Weight = 3 + 2 + 1 = 6
    assert belief.weight == pytest.approx(6.0)
    # Entropy in (0, 1).
    assert 0.0 < belief.entropy < 1.0
    # State should be ACTIVE (weight sufficient, recent).
    assert belief.state == BeliefState.ACTIVE


def test_recompute_belief_deterministic():
    """Same evidence → same result on repeated calls."""
    now = now_utc()
    belief = _make_belief()
    evidence = [
        (Polarity.POSITIVE, 3.0, now - timedelta(days=1)),
        (Polarity.NEGATIVE, 1.5, now - timedelta(days=2)),
        (Polarity.NEUTRAL, 0.5, now - timedelta(days=3)),
    ]

    recompute_belief(belief, evidence, now=now)
    first = (
        belief.conf_pos, belief.conf_neg, belief.conf_neu,
        belief.weight, belief.entropy, belief.state,
    )

    recompute_belief(belief, evidence, now=now)
    second = (
        belief.conf_pos, belief.conf_neg, belief.conf_neu,
        belief.weight, belief.entropy, belief.state,
    )

    assert first == second


def test_recompute_belief_empty_evidence():
    """Empty evidence → uniform prior, weight=0, entropy=1."""
    now = now_utc()
    belief = _make_belief()
    recompute_belief(belief, [], now=now)

    assert belief.conf_pos == pytest.approx(1 / 3)
    assert belief.conf_neg == pytest.approx(1 / 3)
    assert belief.conf_neu == pytest.approx(1 / 3)
    assert belief.weight == 0.0
    assert belief.entropy == pytest.approx(1.0, abs=1e-6)
    # weight=0 < min_weight=1 → BELOW_THRESHOLD
    assert belief.state == BeliefState.BELOW_THRESHOLD


def test_recompute_belief_high_conflict_high_entropy():
    """Balanced pos/neg evidence → high entropy (≈1)."""
    now = now_utc()
    belief = _make_belief()
    evidence = [
        (Polarity.POSITIVE, 10.0, now - timedelta(days=1)),
        (Polarity.NEGATIVE, 10.0, now - timedelta(days=1)),
    ]

    recompute_belief(belief, evidence, now=now)

    # conf_pos ≈ conf_neg ≈ 0.478, conf_neu ≈ 0.043
    assert abs(belief.conf_pos - belief.conf_neg) < 0.01
    # Entropy ≈ 0.766 — high conflict, but not uniform (small prior dilutes)
    assert belief.entropy > 0.7
    assert belief.entropy < 0.85


def test_recompute_belief_order_independent():
    """Evidence order does not affect the result."""
    now = now_utc()
    evidence = [
        (Polarity.POSITIVE, 3.0, now - timedelta(days=1)),
        (Polarity.NEGATIVE, 1.0, now - timedelta(days=2)),
        (Polarity.POSITIVE, 2.0, now - timedelta(days=3)),
        (Polarity.NEUTRAL, 0.5, now - timedelta(days=4)),
    ]

    belief_a = _make_belief()
    recompute_belief(belief_a, evidence, now=now)

    belief_b = _make_belief()
    recompute_belief(belief_b, list(reversed(evidence)), now=now)

    assert belief_a.conf_pos == pytest.approx(belief_b.conf_pos)
    assert belief_a.conf_neg == pytest.approx(belief_b.conf_neg)
    assert belief_a.conf_neu == pytest.approx(belief_b.conf_neu)
    assert belief_a.weight == pytest.approx(belief_b.weight)
    assert belief_a.entropy == pytest.approx(belief_b.entropy)


def test_recompute_belief_pairs_no_timestamps():
    """Evidence as pairs (no timestamps) → last_evidence_at=None → ACTIVE."""
    now = now_utc()
    belief = _make_belief()
    evidence = [("positive", 5.0), ("negative", 2.0)]

    recompute_belief(belief, evidence, now=now)

    assert abs(belief.conf_pos + belief.conf_neg + belief.conf_neu - 1.0) < 1e-9
    assert belief.weight == pytest.approx(7.0)
    assert belief.state == BeliefState.ACTIVE


# ── BeliefParams.from_settings ───────────────────────────────────────────────


def test_belief_params_from_settings():
    """BeliefParams.from_settings works with a Settings-like object."""
    from akasha.settings import Settings

    params = BeliefParams.from_settings(Settings())
    assert params.prior_alpha == 1.0
    assert params.min_weight == 1.0
    assert params.stale_after_days == 180.0


def test_belief_params_from_settings_missing_fields():
    """Missing attributes fall back to defaults."""

    class MinimalSettings:
        pass

    params = BeliefParams.from_settings(MinimalSettings())
    assert params == DEFAULT_BELIEF_PARAMS
