"""
Sentiment-belief derivation — pure, rebuildable Bayesian projection over evidence.

Phase 4 (A)-slice-2: pure computation, no DB queries, no memory→belief extraction,
no recall integration. Belief confidence is SEPARATE from recall salience (it never
feeds the recall ranking axes). New beliefs/evidence are created ONLY via candidate
review (a later slice), never auto-derived here. No background semantic deletion.

A belief's distribution is a Dirichlet posterior mean over {positive, negative,
neutral} from its evidence. Entropy is normalized Shannon entropy in [0, 1].
State is a soft transition from weight + recency. (Entropy is computed and stored,
but high-entropy conflict surfacing is reserved for a later candidate-review slice.)

The projection is DETERMINISTIC and REBUILDABLE purely from the evidence list
(no hidden state, no background mutation). Same evidence → same result.
"""

import math
from dataclasses import dataclass
from datetime import datetime, timedelta

from akasha.enums import BeliefState, Polarity
from akasha.models import SentimentBelief, now_utc


@dataclass(frozen=True)
class BeliefParams:
    """Tunable constants for sentiment-belief derivation.

    Defaults are sensible for general-purpose sentiment projection. Tune via
    Settings (belief_* fields) or construct directly.
    """

    prior_alpha: float = 1.0  # symmetric Dirichlet prior per class (positive/negative/neutral)
    min_weight: float = 1.0  # below this → BELOW_THRESHOLD
    high_entropy: float = 0.85  # >= this → treat as unresolved/conflicting
    # (reserved: not yet used by belief_state; for a later conflict-surfacing slice)
    stale_after_days: float = 180.0  # days since last evidence → STALE

    @classmethod
    def from_settings(cls, settings) -> "BeliefParams":
        """Construct BeliefParams from a Settings object, falling back to defaults.

        Uses getattr so missing fields silently use the class default.
        """
        return cls(
            prior_alpha=getattr(settings, "belief_prior_alpha", cls.prior_alpha),
            min_weight=getattr(settings, "belief_min_weight", cls.min_weight),
            high_entropy=getattr(settings, "belief_high_entropy", cls.high_entropy),
            stale_after_days=getattr(settings, "belief_stale_after_days", cls.stale_after_days),
        )


DEFAULT_BELIEF_PARAMS = BeliefParams()


def bayesian_confidence(
    evidence, params: BeliefParams = DEFAULT_BELIEF_PARAMS,
) -> tuple[float, float, float]:
    """Dirichlet posterior mean over {positive, negative, neutral} from evidence.

    Parameters
    ----------
    evidence : iterable of (polarity, weight)
        Each element is a tuple of (polarity: Polarity | str, weight: float).
        Polarity is compared by string value so both enum members and plain
        strings are accepted.
    params : BeliefParams
        Prior concentration per class.

    Returns
    -------
    tuple[float, float, float]
        (conf_pos, conf_neg, conf_neu) summing to 1.0. Empty evidence →
        uniform prior → (1/3, 1/3, 1/3).
    """
    alpha_pos = params.prior_alpha
    alpha_neg = params.prior_alpha
    alpha_neu = params.prior_alpha

    for polarity, weight in evidence:
        p = str(polarity) if not isinstance(polarity, str) else polarity
        if p == Polarity.POSITIVE:
            alpha_pos += weight
        elif p == Polarity.NEGATIVE:
            alpha_neg += weight
        else:
            alpha_neu += weight

    total = alpha_pos + alpha_neg + alpha_neu
    if total <= 0:
        # Should not happen with positive prior, but safety-clamp.
        return 1 / 3, 1 / 3, 1 / 3
    return (alpha_pos / total, alpha_neg / total, alpha_neu / total)


def belief_entropy(conf_pos: float, conf_neg: float, conf_neu: float) -> float:
    """Normalized Shannon entropy in [0, 1].

    H = -Σ p_i · ln(p_i) / ln(3).  p_i = 0 → 0 contribution.
    1.0 = uniform (max uncertainty), 0.0 = point mass (no uncertainty).
    """
    if conf_pos <= 0 and conf_neg <= 0 and conf_neu <= 0:
        return 0.0

    def _plogp(p: float) -> float:
        return p * math.log(p) if p > 0 else 0.0

    H = -(_plogp(conf_pos) + _plogp(conf_neg) + _plogp(conf_neu))
    # Normalize by ln(3) — the maximum entropy for 3 categories.
    norm = math.log(3)
    if norm <= 0:
        return 0.0
    h = H / norm
    if h < 0:
        return 0.0
    return min(h, 1.0)


def total_weight(evidence) -> float:
    """Sum of all evidence weights (always >= 0)."""
    total = 0.0
    for _, weight in evidence:
        total += weight
    return total if total >= 0 else 0.0


def belief_state(
    weight: float,
    entropy: float,
    *,
    last_evidence_at,
    now: datetime,
    params: BeliefParams = DEFAULT_BELIEF_PARAMS,
) -> BeliefState:
    """Derive belief state from weight, entropy, and recency.

    Parameters
    ----------
    weight : float
        Total evidence weight from total_weight().
    entropy : float
        Normalized Shannon entropy from belief_entropy().
    last_evidence_at : datetime | None
        The max created_at of the belief's evidence. None → no evidence.
    now : datetime
        Current time for staleness check.
    params : BeliefParams

    Returns
    -------
    BeliefState
        BELOW_THRESHOLD if weight < min_weight.
        STALE if last_evidence_at is not None and
              (now - last_evidence_at).days >= stale_after_days.
        ACTIVE otherwise.

    Note
    ----
    SUPERSEDED is set externally when a belief is explicitly replaced — not
    computed here.

    entropy is accepted for forward-compatibility but NOT yet used for state
    transition (reserved for a later conflict-surfacing slice); current state
    uses weight + recency only.
    """
    if weight < params.min_weight:
        return BeliefState.BELOW_THRESHOLD

    if last_evidence_at is not None:
        elapsed = now - last_evidence_at
        if isinstance(elapsed, timedelta) and elapsed.days >= params.stale_after_days:
            return BeliefState.STALE

    return BeliefState.ACTIVE


def recompute_belief(
    belief: SentimentBelief,
    evidence,
    *,
    now: datetime | None = None,
    params: BeliefParams = DEFAULT_BELIEF_PARAMS,
) -> None:
    """Pure projection: recompute a SentimentBelief's fields from its evidence list.

    This is the "rebuildable projection over reviewed/eligible evidence" —
    recompute from the evidence list regenerates the belief. Deterministic:
    same evidence → same result.

    Parameters
    ----------
    belief : SentimentBelief
        The belief to update in-place. Only computed fields are touched.
    evidence : iterable of (polarity, weight, created_at) | iterable of (polarity, weight)
        Evidence entries. If triples, the third element (created_at) is used for
        last_evidence_at timing. If only pairs, last_evidence_at stays None.
    now : datetime | None
        Override for current time (default: now_utc()).
    params : BeliefParams

    Note
    ----
    Does NOT touch the DB or the evidence rows; caller owns persistence.
    """
    resolved_now = now if now is not None else now_utc()
    evidence = list(evidence)

    # Extract polarities + weights for bayesian_confidence.
    pairs = [(e[0], e[1]) for e in evidence]

    conf_pos, conf_neg, conf_neu = bayesian_confidence(pairs, params)
    weight = total_weight(pairs)
    entropy = belief_entropy(conf_pos, conf_neg, conf_neu)

    # Determine last_evidence_at from triples if available.
    last_evidence_at: datetime | None = None
    for e in evidence:
        if len(e) >= 3 and e[2] is not None:
            ts = e[2]
            if last_evidence_at is None or ts > last_evidence_at:
                last_evidence_at = ts

    state = belief_state(
        weight,
        entropy,
        last_evidence_at=last_evidence_at,
        now=resolved_now,
        params=params,
    )

    belief.conf_pos = conf_pos
    belief.conf_neg = conf_neg
    belief.conf_neu = conf_neu
    belief.weight = weight
    belief.entropy = entropy
    belief.state = state


@dataclass(frozen=True)
class BeliefProjection:
    """Pure as-of projection result — never touches a DB row.

    Fields mirror the projected fields of SentimentBelief but are
    computed ephemerally from a filtered evidence set.
    """

    conf_pos: float
    conf_neg: float
    conf_neu: float
    weight: float
    entropy: float
    state: BeliefState


def project_belief_as_of(
    evidence,
    as_of: datetime,
    *,
    now: datetime | None = None,
    params: BeliefParams = DEFAULT_BELIEF_PARAMS,
) -> BeliefProjection:
    """Pure temporal projection: filter evidence by as_of, then project.

    Parameters
    ----------
    evidence : iterable of (polarity, weight, created_at, valid_from, valid_to)
        Each entry is a 5-tuple. valid_from/valid_to may be None.
    as_of : datetime
        Only evidence where (valid_from is None or valid_from <= as_of) AND
        (valid_to is None or valid_to > as_of) is kept.
    now : datetime | None
        Override for current time (default: now_utc()).
    params : BeliefParams

    Returns
    -------
    BeliefProjection
        Ephemeral projection — caller must NOT mutate a DB row from this.
    """
    resolved_now = now if now is not None else now_utc()
    kept = []

    for e in evidence:
        polarity, weight, created_at, valid_from, valid_to = e
        # Temporal eligibility
        if valid_from is not None and valid_from > as_of:
            continue
        if valid_to is not None and valid_to <= as_of:
            continue
        kept.append((polarity, weight, created_at))

    pairs = [(k[0], k[1]) for k in kept]
    conf_pos, conf_neg, conf_neu = bayesian_confidence(pairs, params)
    weight = total_weight(pairs)
    entropy = belief_entropy(conf_pos, conf_neg, conf_neu)

    last_evidence_at: datetime | None = None
    for k in kept:
        ts = k[2]
        if ts is not None:
            if last_evidence_at is None or ts > last_evidence_at:
                last_evidence_at = ts

    state = belief_state(
        weight,
        entropy,
        last_evidence_at=last_evidence_at,
        now=resolved_now,
        params=params,
    )

    return BeliefProjection(
        conf_pos=conf_pos,
        conf_neg=conf_neg,
        conf_neu=conf_neu,
        weight=weight,
        entropy=entropy,
        state=state,
    )
