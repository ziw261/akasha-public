CREATE TABLE memory_candidates (
    id uuid PRIMARY KEY DEFAULT uuid_generate_v4(),
    episode_id uuid REFERENCES episodes(id) ON DELETE SET NULL,
    status text NOT NULL DEFAULT 'pending',
    owner_person_id uuid REFERENCES persons(id),
    family_id uuid REFERENCES families(id),
    platform text,
    memory_type text NOT NULL,
    visibility text NOT NULL,
    source text NOT NULL DEFAULT 'inferred',
    domain text,
    context_id text,
    project_ref text,
    content text NOT NULL,
    confidence double precision NOT NULL DEFAULT 0.5,
    importance double precision NOT NULL DEFAULT 0.5,
    sensitivity integer NOT NULL DEFAULT 1,
    reason text,
    metadata_json jsonb NOT NULL DEFAULT '{}'::jsonb,
    approved_memory_id uuid REFERENCES memories(id) ON DELETE SET NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    resolved_at timestamptz,
    CONSTRAINT ck_memory_candidates_status CHECK (
        status IN ('pending', 'approved', 'rejected')
    ),
    CONSTRAINT ck_memory_candidates_memory_type CHECK (
        memory_type IN (
            'identity',
            'preference',
            'relationship',
            'semantic_fact',
            'episodic_event',
            'procedural_rule',
            'project_memory',
            'commitment',
            'policy_grant'
        )
    ),
    CONSTRAINT ck_memory_candidates_visibility CHECK (
        visibility IN (
            'private_to_person',
            'visible_to_family',
            'visible_in_channel',
            'project_scoped',
            'visible_to_agent_only',
            'operational'
        )
    ),
    CONSTRAINT ck_memory_candidates_source CHECK (
        source IN ('asserted', 'observed', 'inferred', 'learned_from_outcome')
    ),
    CONSTRAINT ck_memory_candidates_confidence CHECK (confidence >= 0 AND confidence <= 1),
    CONSTRAINT ck_memory_candidates_importance CHECK (importance >= 0 AND importance <= 1),
    CONSTRAINT ck_memory_candidates_sensitivity CHECK (sensitivity >= 0 AND sensitivity <= 5)
);

CREATE INDEX ix_memory_candidates_status_created
    ON memory_candidates (status, created_at);

CREATE INDEX ix_memory_candidates_episode
    ON memory_candidates (episode_id)
    WHERE episode_id IS NOT NULL;
