-- Build item B1: job-lease fencing token.
-- Monotonic per-claim generation. claim_memory_job increments lease_epoch; a worker
-- captures it at claim and must present the matching token to complete/fail the job.
-- A stale worker whose lease was reclaimed holds a lower token and is rejected, even
-- if its worker_id collides with the new holder's. Existing rows default 0; the first
-- claim sets it to 1 (a running job therefore always has lease_epoch >= 1).
ALTER TABLE memory_jobs ADD COLUMN lease_epoch integer NOT NULL DEFAULT 0;
