-- 0013: race-proof idempotency for embeddings + reconciliation conflicts.
-- Dedup pre-existing rows, then add uniqueness. Runs in the migrator's single txn; LOCK the
-- tables so concurrent writes during dedup->constraint can't break it.

LOCK TABLE memory_embeddings IN EXCLUSIVE MODE;
LOCK TABLE memory_conflicts IN EXCLUSIVE MODE;

-- memory_embeddings: keep exactly one row per (memory_id, embedding_model_id) (lowest id).
WITH ranked AS (
    SELECT id, ROW_NUMBER() OVER (
        PARTITION BY memory_id, embedding_model_id ORDER BY id ASC
    ) AS rn
    FROM memory_embeddings
)
DELETE FROM memory_embeddings me USING ranked r WHERE me.id = r.id AND r.rn > 1;

-- Guarded so re-running this raw SQL is safe (ADD CONSTRAINT has no IF NOT EXISTS).
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint WHERE conname = 'uq_memory_embeddings_memory_model'
    ) THEN
        ALTER TABLE memory_embeddings
            ADD CONSTRAINT uq_memory_embeddings_memory_model
            UNIQUE (memory_id, embedding_model_id);
    END IF;
END $$;

-- memory_conflicts: keep exactly one OPEN row per UNORDERED pair (oldest); leave non-open rows.
WITH ranked AS (
    SELECT id, ROW_NUMBER() OVER (
        PARTITION BY LEAST(memory_id, conflicts_with_memory_id),
                     GREATEST(memory_id, conflicts_with_memory_id)
        ORDER BY created_at ASC, id ASC
    ) AS rn
    FROM memory_conflicts
    WHERE status = 'open'
)
DELETE FROM memory_conflicts mc USING ranked r WHERE mc.id = r.id AND r.rn > 1;

CREATE UNIQUE INDEX IF NOT EXISTS ux_memory_conflicts_open_unordered_pair
    ON memory_conflicts (
        LEAST(memory_id, conflicts_with_memory_id),
        GREATEST(memory_id, conflicts_with_memory_id)
    )
    WHERE status = 'open';
