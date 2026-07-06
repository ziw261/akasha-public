ALTER TABLE sentiment_belief_evidence
    ADD COLUMN valid_from      timestamptz NULL,
    ADD COLUMN valid_to        timestamptz NULL,
    ADD COLUMN valid_time_basis text NULL;

-- Backfill existing rows conservatively: their event time is unknown, so use the
-- row's own created_at and mark the basis as the default (NOT explicit/inferred).
UPDATE sentiment_belief_evidence
   SET valid_from = created_at,
       valid_time_basis = 'source_memory_created_at'
 WHERE valid_from IS NULL;
