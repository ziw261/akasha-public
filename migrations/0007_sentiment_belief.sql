CREATE TABLE sentiment_belief (
    id uuid PRIMARY KEY DEFAULT uuid_generate_v4(),
    subject_person_id uuid NOT NULL REFERENCES persons(id) ON DELETE CASCADE,
    object text NOT NULL,
    aspect text,
    visibility text NOT NULL,
    owner_person_id uuid REFERENCES persons(id),
    family_id uuid REFERENCES families(id),
    platform text,
    context_id text,
    project_ref text,
    conf_pos double precision NOT NULL DEFAULT 0 CHECK (conf_pos BETWEEN 0 AND 1),
    conf_neg double precision NOT NULL DEFAULT 0 CHECK (conf_neg BETWEEN 0 AND 1),
    conf_neu double precision NOT NULL DEFAULT 1 CHECK (conf_neu BETWEEN 0 AND 1),
    weight double precision NOT NULL DEFAULT 0 CHECK (weight >= 0),
    entropy double precision NOT NULL DEFAULT 0 CHECK (entropy >= 0),
    summary text NOT NULL DEFAULT '',
    reason text NOT NULL DEFAULT '',
    state text NOT NULL DEFAULT 'active',
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now()
);

CREATE UNIQUE INDEX ux_sentiment_belief_scope ON sentiment_belief (
    subject_person_id, object, aspect, visibility, owner_person_id, family_id, platform, context_id, project_ref
) NULLS NOT DISTINCT;

CREATE INDEX ix_sentiment_belief_subject ON sentiment_belief (subject_person_id, visibility);

CREATE TABLE sentiment_belief_evidence (
    id uuid PRIMARY KEY DEFAULT uuid_generate_v4(),
    belief_id uuid NOT NULL REFERENCES sentiment_belief(id) ON DELETE CASCADE,
    source_memory_id uuid NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
    polarity text NOT NULL,
    weight double precision NOT NULL DEFAULT 1.0 CHECK (weight >= 0),
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX ix_sentiment_belief_evidence_belief ON sentiment_belief_evidence (belief_id);
CREATE INDEX ix_sentiment_belief_evidence_source ON sentiment_belief_evidence (source_memory_id);
