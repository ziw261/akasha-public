CREATE TABLE memory_entities (
    id uuid PRIMARY KEY DEFAULT uuid_generate_v4(),
    entity_type text NOT NULL,
    canonical_name text NOT NULL,
    family_id uuid REFERENCES families(id),
    aliases_json jsonb NOT NULL DEFAULT '[]'::jsonb,
    metadata_json jsonb NOT NULL DEFAULT '{}'::jsonb,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now()
);

CREATE UNIQUE INDEX ux_memory_entities_identity
    ON memory_entities (entity_type, lower(canonical_name), family_id)
    NULLS NOT DISTINCT;

CREATE INDEX ix_memory_entities_family_type
    ON memory_entities (family_id, entity_type);

CREATE TABLE memory_entity_mentions (
    id uuid PRIMARY KEY DEFAULT uuid_generate_v4(),
    entity_id uuid NOT NULL REFERENCES memory_entities(id) ON DELETE CASCADE,
    memory_id uuid NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
    source_text text,
    created_at timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT uq_memory_entity_mention UNIQUE (entity_id, memory_id)
);

CREATE INDEX ix_memory_entity_mentions_entity
    ON memory_entity_mentions (entity_id);

CREATE INDEX ix_memory_entity_mentions_memory
    ON memory_entity_mentions (memory_id);

CREATE TABLE memory_relationships (
    id uuid PRIMARY KEY DEFAULT uuid_generate_v4(),
    subject_entity_id uuid NOT NULL REFERENCES memory_entities(id) ON DELETE CASCADE,
    predicate text NOT NULL,
    object_entity_id uuid REFERENCES memory_entities(id) ON DELETE CASCADE,
    object_value text,
    source_memory_id uuid REFERENCES memories(id) ON DELETE SET NULL,
    confidence double precision NOT NULL DEFAULT 1.0,
    valid_from timestamptz,
    valid_until timestamptz,
    metadata_json jsonb NOT NULL DEFAULT '{}'::jsonb,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT ck_memory_relationships_object CHECK (
        (object_entity_id IS NOT NULL) <> (object_value IS NOT NULL)
    ),
    CONSTRAINT ck_memory_relationships_confidence CHECK (
        confidence >= 0 AND confidence <= 1
    )
);

CREATE INDEX ix_memory_relationships_subject
    ON memory_relationships (subject_entity_id, predicate);

CREATE INDEX ix_memory_relationships_object
    ON memory_relationships (object_entity_id, predicate)
    WHERE object_entity_id IS NOT NULL;

CREATE INDEX ix_memory_relationships_source_memory
    ON memory_relationships (source_memory_id)
    WHERE source_memory_id IS NOT NULL;
