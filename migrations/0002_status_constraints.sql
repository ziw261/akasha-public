ALTER TABLE memory_conflicts
    ADD CONSTRAINT ck_memory_conflicts_status CHECK (
        status IN ('open', 'resolved', 'dismissed')
    );

ALTER TABLE memory_jobs
    ADD CONSTRAINT ck_memory_jobs_status CHECK (
        status IN ('queued', 'running', 'completed', 'failed')
    );
