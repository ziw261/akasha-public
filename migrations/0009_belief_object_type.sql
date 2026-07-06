ALTER TABLE sentiment_belief_candidate ADD COLUMN object_type text NOT NULL DEFAULT 'thing';
ALTER TABLE sentiment_belief ADD COLUMN object_type text NOT NULL DEFAULT 'thing';
