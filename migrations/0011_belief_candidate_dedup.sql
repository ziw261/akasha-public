-- Build item #3: belief-candidate dedup constraint.
-- Pre-flight dedupe of ONLY pending/approved rows, then partial unique expression index.
-- Rejected rows are deliberately left alone (rejected-blocks-forever would prevent
-- human re-assertion). The index covers pending+approved only.
--
-- Normalization MUST match Python normalize() == re.sub(r"\s+"," ", s.strip().lower())
-- EXACTLY: strip() drops ALL edge whitespace (tabs/newlines), so we collapse every
-- whitespace run to a single space FIRST, THEN btrim (btrim alone only trims spaces
-- and would leave an edge tab as a literal edge space → parity drift, dedup bypass).

-- Pre-flight: delete duplicate pending/approved rows sharing the normalized key,
-- keeping the best per key (approved before pending, then earliest created_at).
DELETE FROM sentiment_belief_candidate
WHERE  id IN (
    SELECT id
    FROM (
        SELECT id,
               row_number() OVER (
                   PARTITION BY subject_person_id,
                                source_memory_id,
                                btrim(regexp_replace(lower(object), '\s+', ' ', 'g')),
                                COALESCE(btrim(regexp_replace(lower(aspect), '\s+', ' ', 'g')), ''),
                                polarity
                   ORDER BY CASE status WHEN 'approved' THEN 0 ELSE 1 END,
                            created_at ASC
               ) AS rn
        FROM   sentiment_belief_candidate
        WHERE  status IN ('pending', 'approved')
    ) AS dupe
    WHERE  rn > 1
);

-- Partial unique expression index on the normalized candidate key,
-- covering only pending/approved rows (evidence-integrity-critical statuses).
CREATE UNIQUE INDEX IF NOT EXISTS ux_sentiment_belief_candidate_norm
    ON sentiment_belief_candidate (
        subject_person_id,
        source_memory_id,
        btrim(regexp_replace(lower(object), '\s+', ' ', 'g')),
        COALESCE(btrim(regexp_replace(lower(aspect), '\s+', ' ', 'g')), ''),
        polarity
    )
    WHERE status IN ('pending', 'approved');
