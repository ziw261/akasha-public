ALTER TABLE memories
    ADD COLUMN valence double precision,
    ADD COLUMN arousal double precision,
    ADD COLUMN dominance double precision,
    ADD COLUMN salience_weight double precision NOT NULL DEFAULT 0,
    ADD COLUMN unresolved boolean NOT NULL DEFAULT false,
    ADD COLUMN last_reinforced_at timestamptz;

ALTER TABLE memories
    ADD CONSTRAINT ck_memories_valence CHECK (valence IS NULL OR (valence >= -1 AND valence <= 1)),
    ADD CONSTRAINT ck_memories_arousal CHECK (arousal IS NULL OR (arousal >= 0 AND arousal <= 1)),
    ADD CONSTRAINT ck_memories_dominance CHECK (dominance IS NULL OR (dominance >= 0 AND dominance <= 1)),
    ADD CONSTRAINT ck_memories_salience_weight CHECK (salience_weight >= 0 AND salience_weight <= 1);

CREATE TABLE persona_mood (
    id uuid PRIMARY KEY DEFAULT uuid_generate_v4(),
    persona text NOT NULL,
    subject_person_id uuid REFERENCES persons(id),
    visibility text NOT NULL,
    owner_person_id uuid REFERENCES persons(id),
    family_id uuid REFERENCES families(id),
    context_id text,
    project_ref text,
    platform text,
    surface_context text,
    valence double precision NOT NULL DEFAULT 0,
    arousal double precision,
    dominance double precision,
    baseline double precision NOT NULL DEFAULT 0,
    last_updated_at timestamptz NOT NULL DEFAULT now(),
    version integer NOT NULL DEFAULT 1,
    metadata_json jsonb NOT NULL DEFAULT '{}'::jsonb,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT ck_persona_mood_persona CHECK (
        persona IN ('nanami', 'claude_worker', 'codex_worker', 'other')
    ),
    CONSTRAINT ck_persona_mood_visibility CHECK (
        visibility IN (
            'private_to_person',
            'visible_to_family',
            'visible_in_channel',
            'project_scoped',
            'visible_to_agent_only',
            'operational'
        )
    ),
    CONSTRAINT ck_persona_mood_surface_context CHECK (
        surface_context IS NULL OR surface_context IN (
            'discord_dm',
            'family_channel',
            'private_cli',
            'repo_cli',
            'group_chat',
            'other'
        )
    ),
    CONSTRAINT ck_persona_mood_valence CHECK (valence >= -1 AND valence <= 1),
    CONSTRAINT ck_persona_mood_arousal CHECK (arousal IS NULL OR (arousal >= 0 AND arousal <= 1)),
    CONSTRAINT ck_persona_mood_dominance CHECK (
        dominance IS NULL OR (dominance >= 0 AND dominance <= 1)
    ),
    CONSTRAINT ck_persona_mood_baseline CHECK (baseline >= -1 AND baseline <= 1)
);

CREATE UNIQUE INDEX ux_persona_mood_scope ON persona_mood (
    persona,
    subject_person_id,
    visibility,
    owner_person_id,
    family_id,
    context_id,
    project_ref,
    platform
) NULLS NOT DISTINCT;

CREATE INDEX ix_persona_mood_lookup ON persona_mood (persona, visibility);

CREATE TABLE persona_mood_evidence (
    id uuid PRIMARY KEY DEFAULT uuid_generate_v4(),
    persona_mood_id uuid NOT NULL REFERENCES persona_mood(id) ON DELETE CASCADE,
    source_memory_id uuid NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
    valence_delta double precision NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX ix_persona_mood_evidence_mood ON persona_mood_evidence (persona_mood_id);
CREATE INDEX ix_persona_mood_evidence_source ON persona_mood_evidence (source_memory_id);
