CREATE TABLE hindsight_sync (
    memory_id uuid PRIMARY KEY REFERENCES memories(id) ON DELETE CASCADE,
    bank_id text NOT NULL,
    doc_id text NOT NULL,
    content_hash text NOT NULL,
    status text NOT NULL DEFAULT 'synced',
    synced_at timestamptz,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX ix_hindsight_sync_bank ON hindsight_sync (bank_id);
CREATE INDEX ix_hindsight_sync_status ON hindsight_sync (status);
