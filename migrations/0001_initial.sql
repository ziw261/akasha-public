CREATE EXTENSION IF NOT EXISTS "uuid-ossp";
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE families (
    id uuid PRIMARY KEY DEFAULT uuid_generate_v4(),
    display_name text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE persons (
    id uuid PRIMARY KEY DEFAULT uuid_generate_v4(),
    family_id uuid REFERENCES families(id),
    display_name text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE person_identities (
    id uuid PRIMARY KEY DEFAULT uuid_generate_v4(),
    person_id uuid NOT NULL REFERENCES persons(id) ON DELETE CASCADE,
    platform text NOT NULL,
    platform_user_id text NOT NULL,
    display_name text,
    created_at timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT uq_person_identity_platform_user UNIQUE (platform, platform_user_id)
);

CREATE TABLE conversation_contexts (
    id uuid PRIMARY KEY DEFAULT uuid_generate_v4(),
    platform text NOT NULL,
    context_id text NOT NULL,
    context_type text NOT NULL,
    family_id uuid REFERENCES families(id),
    display_name text,
    created_at timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT uq_conversation_context_platform_id UNIQUE (platform, context_id)
);

CREATE TABLE episodes (
    id uuid PRIMARY KEY DEFAULT uuid_generate_v4(),
    actor_person_id uuid REFERENCES persons(id),
    platform text NOT NULL,
    context_id text,
    source_ref text,
    content text NOT NULL,
    metadata_json jsonb NOT NULL DEFAULT '{}'::jsonb,
    created_at timestamptz NOT NULL DEFAULT now(),
    expires_at timestamptz
);

CREATE TABLE memories (
    id uuid PRIMARY KEY DEFAULT uuid_generate_v4(),
    owner_person_id uuid REFERENCES persons(id),
    family_id uuid REFERENCES families(id),
    platform text,
    memory_type text NOT NULL,
    status text NOT NULL DEFAULT 'active',
    visibility text NOT NULL,
    source text NOT NULL,
    domain text,
    context_id text,
    project_ref text,
    content text NOT NULL,
    confidence double precision NOT NULL DEFAULT 1.0,
    importance double precision NOT NULL DEFAULT 0.5,
    sensitivity integer NOT NULL DEFAULT 1,
    event_date timestamptz,
    valid_from timestamptz,
    valid_until timestamptz,
    expires_at timestamptz,
    last_recalled_at timestamptz,
    access_count integer NOT NULL DEFAULT 0,
    reinforcement_count integer NOT NULL DEFAULT 0,
    supersedes_id uuid REFERENCES memories(id),
    superseded_by_id uuid REFERENCES memories(id),
    derived_from_id uuid REFERENCES memories(id),
    metadata_json jsonb NOT NULL DEFAULT '{}'::jsonb,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT ck_memories_memory_type CHECK (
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
    CONSTRAINT ck_memories_status CHECK (
        status IN ('active', 'deprecated', 'contested', 'invalidated', 'expired', 'deleted')
    ),
    CONSTRAINT ck_memories_visibility CHECK (
        visibility IN (
            'private_to_person',
            'visible_to_family',
            'visible_in_channel',
            'project_scoped',
            'visible_to_agent_only',
            'operational'
        )
    ),
    CONSTRAINT ck_memories_source CHECK (
        source IN ('asserted', 'observed', 'inferred', 'learned_from_outcome')
    ),
    CONSTRAINT ck_memories_confidence CHECK (confidence >= 0 AND confidence <= 1),
    CONSTRAINT ck_memories_importance CHECK (importance >= 0 AND importance <= 1),
    CONSTRAINT ck_memories_sensitivity CHECK (sensitivity >= 0 AND sensitivity <= 5)
);

CREATE INDEX ix_memories_active_visibility ON memories (status, visibility);
CREATE INDEX ix_memories_owner_visibility ON memories (owner_person_id, visibility);
CREATE INDEX ix_memories_family_visibility ON memories (family_id, visibility);
CREATE INDEX ix_memories_platform_context ON memories (platform, context_id);
CREATE INDEX ix_memories_context_id ON memories (context_id);
CREATE INDEX ix_memories_project_ref ON memories (project_ref);

CREATE TABLE memory_embeddings (
    id uuid PRIMARY KEY DEFAULT uuid_generate_v4(),
    memory_id uuid NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
    embedding_model_id text NOT NULL,
    embedding vector,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE memory_sources (
    id uuid PRIMARY KEY DEFAULT uuid_generate_v4(),
    memory_id uuid NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
    episode_id uuid NOT NULL REFERENCES episodes(id) ON DELETE CASCADE,
    created_at timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT uq_memory_source_pair UNIQUE (memory_id, episode_id)
);

CREATE TABLE memory_access_policies (
    id uuid PRIMARY KEY DEFAULT uuid_generate_v4(),
    subject_agent text NOT NULL DEFAULT 'any',
    actor_person_id uuid REFERENCES persons(id),
    context_type text NOT NULL DEFAULT 'any',
    memory_scope text NOT NULL DEFAULT 'any',
    memory_type text NOT NULL DEFAULT 'any',
    sensitivity_max integer,
    decision text NOT NULL,
    expires_at timestamptz,
    created_by_admin text,
    reason text,
    created_at timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT ck_memory_access_policies_decision CHECK (decision IN ('allow', 'deny')),
    CONSTRAINT ck_memory_access_policies_sensitivity CHECK (
        sensitivity_max IS NULL OR (sensitivity_max >= 0 AND sensitivity_max <= 5)
    )
);

CREATE INDEX ix_memory_access_policies_match
    ON memory_access_policies (
        subject_agent,
        actor_person_id,
        context_type,
        memory_scope,
        memory_type,
        expires_at
    );

CREATE TABLE temporary_access_grants (
    id uuid PRIMARY KEY DEFAULT uuid_generate_v4(),
    subject_agent text NOT NULL,
    actor_person_id uuid REFERENCES persons(id),
    memory_scope text NOT NULL,
    memory_type text NOT NULL DEFAULT 'any',
    context_id text,
    purpose text NOT NULL DEFAULT 'any',
    expires_at timestamptz NOT NULL,
    grantor_person_id uuid REFERENCES persons(id),
    reason text,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX ix_temporary_access_grants_match
    ON temporary_access_grants (
        subject_agent,
        actor_person_id,
        memory_scope,
        memory_type,
        context_id,
        purpose,
        expires_at
    );

CREATE TABLE memory_conflicts (
    id uuid PRIMARY KEY DEFAULT uuid_generate_v4(),
    memory_id uuid NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
    conflicts_with_memory_id uuid NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
    status text NOT NULL DEFAULT 'open',
    reason text,
    created_at timestamptz NOT NULL DEFAULT now(),
    resolved_at timestamptz
);

CREATE TABLE compiled_blocks (
    id uuid PRIMARY KEY DEFAULT uuid_generate_v4(),
    block_scope text NOT NULL,
    owner_person_id uuid REFERENCES persons(id),
    family_id uuid REFERENCES families(id),
    platform text,
    context_id text,
    project_ref text,
    content text NOT NULL,
    source_version integer NOT NULL DEFAULT 1,
    token_estimate integer NOT NULL DEFAULT 0,
    invalidated_at timestamptz,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT ck_compiled_blocks_scope CHECK (
        block_scope IN (
            'private_to_person',
            'visible_to_family',
            'visible_in_channel',
            'project_scoped',
            'visible_to_agent_only',
            'operational'
        )
    )
);

CREATE UNIQUE INDEX ux_compiled_blocks_scope
    ON compiled_blocks (
        block_scope,
        owner_person_id,
        family_id,
        platform,
        context_id,
        project_ref
    )
    NULLS NOT DISTINCT;

CREATE TABLE memory_jobs (
    id uuid PRIMARY KEY DEFAULT uuid_generate_v4(),
    job_type text NOT NULL,
    status text NOT NULL DEFAULT 'queued',
    idempotency_key text,
    payload_json jsonb NOT NULL DEFAULT '{}'::jsonb,
    attempts integer NOT NULL DEFAULT 0,
    run_after timestamptz NOT NULL DEFAULT now(),
    locked_at timestamptz,
    locked_by text,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now()
);

CREATE UNIQUE INDEX ux_memory_jobs_idempotency_key
    ON memory_jobs (idempotency_key)
    WHERE idempotency_key IS NOT NULL;

CREATE TABLE memory_audit_log (
    id uuid PRIMARY KEY DEFAULT uuid_generate_v4(),
    action text NOT NULL,
    memory_id uuid REFERENCES memories(id),
    actor_person_id uuid REFERENCES persons(id),
    caller_agent text NOT NULL,
    surface_context text NOT NULL,
    context_id text,
    reason text,
    metadata_json jsonb NOT NULL DEFAULT '{}'::jsonb,
    created_at timestamptz NOT NULL DEFAULT now()
);
