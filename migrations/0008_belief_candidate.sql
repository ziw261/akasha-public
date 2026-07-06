CREATE TABLE sentiment_belief_candidate (
    id uuid PRIMARY KEY DEFAULT uuid_generate_v4(),
    subject_person_id uuid NOT NULL REFERENCES persons(id) ON DELETE CASCADE,
    object text NOT NULL,
    aspect text,
    source_memory_id uuid NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
    polarity text NOT NULL,
    weight double precision NOT NULL DEFAULT 1.0 CHECK (weight >= 0),
    visibility text NOT NULL,
    owner_person_id uuid REFERENCES persons(id),
    family_id uuid REFERENCES families(id),
    platform text,
    context_id text,
    project_ref text,
    summary text NOT NULL DEFAULT '',
    reason text NOT NULL DEFAULT '',
    status text NOT NULL DEFAULT 'pending',
    approved_belief_id uuid REFERENCES sentiment_belief(id),
    resolved_at timestamptz,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX ix_sentiment_belief_candidate_status ON sentiment_belief_candidate (status);
CREATE INDEX ix_sentiment_belief_candidate_source ON sentiment_belief_candidate (source_memory_id);
CREATE INDEX ix_sentiment_belief_candidate_subject ON sentiment_belief_candidate (subject_person_id, visibility);

ALTER TABLE sentiment_belief_evidence ADD CONSTRAINT ux_sentiment_belief_evidence_unique UNIQUE (belief_id, source_memory_id, polarity);
