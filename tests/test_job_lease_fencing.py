import os
from datetime import timedelta
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text

from akasha.api import create_app
from akasha.db import make_session_factory, session_scope
from akasha.models import MemoryJob, now_utc
from akasha.schemas import MemoryJobClaimRequest, MemoryJobCreate, MemoryJobFailRequest
from akasha.service import (
    PolicyError,
    _get_locked_job,
    claim_memory_job,
    complete_memory_job,
    enqueue_memory_job,
    fail_memory_job,
)
from akasha.settings import Settings

_DB_SKIP = pytest.mark.skipif(
    not os.environ.get("AKASHA_TEST_DATABASE_URL"),
    reason="AKASHA_TEST_DATABASE_URL is not set",
)

pytestmark = _DB_SKIP

_TRUNCATE_MEMORY_JOBS = text("TRUNCATE memory_jobs RESTART IDENTITY CASCADE")


@pytest.fixture(autouse=True)
def _truncate_memory_jobs():
    url = os.environ.get("AKASHA_TEST_DATABASE_URL")
    if not url:
        yield
        return
    engine = create_engine(url)
    with engine.begin() as connection:
        connection.execute(_TRUNCATE_MEMORY_JOBS)
    engine.dispose()
    yield


@pytest.fixture
def session_factory():
    factory = make_session_factory(Settings(database_url=os.environ["AKASHA_TEST_DATABASE_URL"]))
    yield factory
    factory.kw["bind"].dispose()


def _enqueue_job(session, job_type: str = "lease.fence") -> MemoryJob:
    return enqueue_memory_job(
        session,
        MemoryJobCreate(
            job_type=job_type,
            payload={"marker": str(uuid4())},
            idempotency_key=f"{job_type}:{uuid4()}",
            run_after=now_utc(),
        ),
    )


def _claim_job(session, worker_id: str, job_type: str = "lease.fence") -> MemoryJob:
    job = claim_memory_job(
        session,
        MemoryJobClaimRequest(worker_id=worker_id, job_types=[job_type], lease_seconds=30),
    )
    assert job is not None
    return job


def _force_lease_stale(session, job_id):
    job = session.get(MemoryJob, job_id)
    assert job is not None
    job.locked_at = now_utc() - timedelta(hours=1)
    session.flush()


def _claim_then_reclaim(session_factory, job_type: str = "lease.fence"):
    with session_scope(session_factory) as session:
        job = _enqueue_job(session, job_type)
        job_id = job.id
        claimed = _claim_job(session, "worker-a", job_type)
        token1 = claimed.lease_epoch
        assert token1 == 1

    with session_scope(session_factory) as session:
        _force_lease_stale(session, job_id)

    with session_scope(session_factory) as session:
        reclaimed = _claim_job(session, "worker-b", job_type)
        assert reclaimed.id == job_id
        token2 = reclaimed.lease_epoch
        assert token2 > token1

    return job_id, token1, token2


def test_claim_increments_lease_epoch_monotonically(session_factory):
    with session_scope(session_factory) as session:
        job = _enqueue_job(session)
        job_id = job.id
        claimed = _claim_job(session, "worker-a")
        assert claimed.id == job_id
        assert claimed.lease_epoch == 1

        _force_lease_stale(session, job_id)
        reclaimed = _claim_job(session, "worker-b")
        assert reclaimed.id == job_id
        assert reclaimed.lease_epoch == 2


def test_stale_completion_token_rejected_after_reclaim(session_factory):
    job_id, token1, token2 = _claim_then_reclaim(session_factory)

    with session_scope(session_factory) as session:
        with pytest.raises(PolicyError, match="job is not locked by worker"):
            complete_memory_job(session, job_id, "worker-a", token1)

        with pytest.raises(PolicyError, match="job lease token mismatch"):
            complete_memory_job(session, job_id, "worker-b", token1)

        completed = complete_memory_job(session, job_id, "worker-b", token2)
        assert completed.status == "completed"
        assert completed.locked_by is None
        assert completed.locked_at is None


def test_stale_failure_token_rejected_after_reclaim(session_factory):
    job_id, token1, token2 = _claim_then_reclaim(session_factory)

    with session_scope(session_factory) as session:
        with pytest.raises(PolicyError, match="job lease token mismatch"):
            fail_memory_job(
                session,
                job_id,
                MemoryJobFailRequest(
                    worker_id="worker-b",
                    lease_token=token1,
                    reason="stale failure",
                ),
            )

        job = session.get(MemoryJob, job_id)
        assert job is not None
        assert job.status == "running"
        assert job.locked_by == "worker-b"
        assert job.lease_epoch == token2


def test_missing_token_rejected_for_fenced_job(session_factory):
    with session_scope(session_factory) as session:
        job = _enqueue_job(session)
        claimed = _claim_job(session, "worker-a")
        assert claimed.id == job.id
        assert claimed.lease_epoch == 1

        with pytest.raises(PolicyError, match="job lease token mismatch"):
            complete_memory_job(session, job.id, "worker-a", lease_token=None)

        with pytest.raises(PolicyError, match="job lease token mismatch"):
            fail_memory_job(
                session,
                job.id,
                MemoryJobFailRequest(
                    worker_id="worker-a",
                    lease_token=None,
                    reason="missing token",
                ),
            )


def test_correct_token_completes_and_clears_lock(session_factory):
    with session_scope(session_factory) as session:
        job = _enqueue_job(session)
        claimed = _claim_job(session, "worker-a")
        lease_token = claimed.lease_epoch

        completed = complete_memory_job(session, job.id, "worker-a", lease_token)
        assert completed.status == "completed"
        assert completed.locked_by is None
        assert completed.locked_at is None


def test_last_ditch_guarded_lookup_does_not_clobber_reclaimed_job(session_factory):
    job_id, token1, token2 = _claim_then_reclaim(session_factory)

    with session_scope(session_factory) as session:
        with pytest.raises(PolicyError, match="job is not locked by worker"):
            _get_locked_job(session, job_id, "worker-a", token1)

        with pytest.raises(PolicyError, match="job lease token mismatch"):
            _get_locked_job(session, job_id, "worker-b", token1)

        job = session.get(MemoryJob, job_id)
        assert job is not None
        assert job.status == "running"
        assert job.locked_by == "worker-b"
        assert job.locked_at is not None
        assert job.lease_epoch == token2


def test_api_complete_requires_and_accepts_lease_token():
    client = TestClient(
        create_app(Settings(database_url=os.environ["AKASHA_TEST_DATABASE_URL"])),
        raise_server_exceptions=False,
    )

    enqueue_response = client.post(
        "/v1/jobs",
        json={
            "job_type": "lease.api",
            "payload": {"marker": str(uuid4())},
            "idempotency_key": f"lease.api:{uuid4()}",
        },
    )
    enqueue_response.raise_for_status()
    job_id = enqueue_response.json()["id"]

    claim_response = client.post(
        "/v1/jobs/claim",
        json={"worker_id": "api-worker", "job_types": ["lease.api"]},
    )
    claim_response.raise_for_status()
    lease_token = claim_response.json()["lease_epoch"]
    assert lease_token == 1

    missing_token_response = client.post(
        f"/v1/jobs/{job_id}/complete",
        json={"worker_id": "api-worker"},
    )
    assert missing_token_response.status_code == 409
    assert missing_token_response.json()["detail"] == "job lease token mismatch"

    complete_response = client.post(
        f"/v1/jobs/{job_id}/complete",
        json={"worker_id": "api-worker", "lease_token": lease_token},
    )
    complete_response.raise_for_status()
    assert complete_response.json()["status"] == "completed"
    assert complete_response.json()["locked_by"] is None
    assert complete_response.json()["locked_at"] is None
