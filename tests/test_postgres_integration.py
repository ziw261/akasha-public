import os
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from typer.testing import CliRunner

from akasha import mcp_server
from akasha.api import create_app
from akasha.cli import app as cli_app
from akasha.db import make_session_factory, session_scope
from akasha.embeddings import HashEmbeddingGenerator
from akasha.models import MemoryJob, now_utc
from akasha.schemas import MemoryJobClaimRequest
from akasha.service import claim_memory_job, run_memory_job_once
from akasha.settings import Settings

pytestmark = pytest.mark.skipif(
    not os.environ.get("AKASHA_TEST_DATABASE_URL"),
    reason="AKASHA_TEST_DATABASE_URL is not set",
)

runner = CliRunner()


def test_family_memory_does_not_cross_family_scope_in_postgres(monkeypatch):
    client = TestClient(create_app(Settings(database_url=os.environ["AKASHA_TEST_DATABASE_URL"])))
    engine = create_engine(os.environ["AKASHA_TEST_DATABASE_URL"])
    marker = f"akasha-integration-{uuid4()}"

    ready_response = client.get("/readyz")
    ready_response.raise_for_status()
    assert ready_response.json() == {"status": "ready"}
    with engine.begin() as connection:
        assert connection.scalar(
            text("SELECT 1 FROM schema_migrations WHERE version = '0004_memory_candidates.sql'")
        )

    job_response = client.post(
        "/v1/jobs",
        json={
            "job_type": "integration.echo",
            "payload": {"marker": marker},
            "idempotency_key": f"job-{marker}",
        },
    )
    job_response.raise_for_status()
    job_id = job_response.json()["id"]

    duplicate_job_response = client.post(
        "/v1/jobs",
        json={
            "job_type": "integration.echo",
            "payload": {"marker": "ignored"},
            "idempotency_key": f"job-{marker}",
        },
    )
    duplicate_job_response.raise_for_status()
    assert duplicate_job_response.json()["id"] == job_id
    assert duplicate_job_response.json()["payload_json"] == {"marker": marker}

    claim_response = client.post(
        "/v1/jobs/claim",
        json={"worker_id": "integration-worker", "job_types": ["integration.echo"]},
    )
    claim_response.raise_for_status()
    assert claim_response.json()["id"] == job_id
    assert claim_response.json()["status"] == "running"
    assert claim_response.json()["attempts"] == 1
    lease_token = claim_response.json()["lease_epoch"]

    wrong_worker_complete_response = client.post(
        f"/v1/jobs/{job_id}/complete",
        json={"worker_id": "other-worker"},
    )
    assert wrong_worker_complete_response.status_code == 409

    complete_response = client.post(
        f"/v1/jobs/{job_id}/complete",
        json={"worker_id": "integration-worker", "lease_token": lease_token},
    )
    complete_response.raise_for_status()
    assert complete_response.json()["status"] == "completed"
    with pytest.raises(Exception, match="ck_memory_jobs_status"):
        with engine.begin() as connection:
            connection.execute(
                text(
                    """
                    INSERT INTO memory_jobs (job_type, status)
                    VALUES ('integration.invalid', 'not-a-status')
                    """
                )
            )

    empty_claim_response = client.post(
        "/v1/jobs/claim",
        json={"worker_id": "integration-worker", "job_types": ["integration.echo"]},
    )
    empty_claim_response.raise_for_status()
    assert empty_claim_response.json() is None

    family_response = client.post("/v1/families", json={"display_name": "Integration Family"})
    family_response.raise_for_status()
    family_id = family_response.json()["id"]

    other_family_response = client.post("/v1/families", json={"display_name": "Other Family"})
    other_family_response.raise_for_status()
    other_family_id = other_family_response.json()["id"]

    person_response = client.post(
        "/v1/persons",
        json={"display_name": "Integration User", "family_id": family_id},
    )
    person_response.raise_for_status()
    person = person_response.json()

    context = {
        "caller_agent": "hermes",
        "persona": "nanami",
        "platform": "discord",
        "actor_person_id": person["id"],
        "family_id": family_id,
        "surface_context": "family_channel",
        "context_id": "family-channel",
        "purpose": "chat",
    }
    other_context = dict(context, family_id=other_family_id)
    private_context = dict(context, surface_context="discord_dm", context_id="dm-channel")

    compiled_job_response = client.post(
        "/v1/jobs",
        json={
            "job_type": "compiled_block.upsert",
            "payload": {
                "context": context,
                "block": {
                    "block_scope": "visible_to_family",
                    "family_id": family_id,
                    "content": "compiled integration block",
                    "source_version": 1,
                },
            },
        },
    )
    compiled_job_response.raise_for_status()
    factory = make_session_factory(Settings(database_url=os.environ["AKASHA_TEST_DATABASE_URL"]))
    with session_scope(factory) as session:
        no_job = run_memory_job_once(
            session,
            "integration-worker",
            ["not.integration"],
        )
        assert no_job is None
        compiled_job = run_memory_job_once(
            session,
            "integration-worker",
            ["compiled_block.upsert"],
        )
        assert compiled_job is not None
        assert compiled_job.status == "completed"
    factory.kw["bind"].dispose()

    compiled_prompt_response = client.post(
        "/v1/prompt-packet",
        json={"context": context, "memory_limit": 0, "block_limit": 5},
    )
    compiled_prompt_response.raise_for_status()
    assert [
        block["content"] for block in compiled_prompt_response.json()["blocks"]
    ] == ["compiled integration block"]

    unknown_job_response = client.post(
        "/v1/jobs",
        json={"job_type": "integration.unknown", "payload": {}},
    )
    unknown_job_response.raise_for_status()
    unknown_factory = make_session_factory(
        Settings(database_url=os.environ["AKASHA_TEST_DATABASE_URL"])
    )
    with session_scope(unknown_factory) as session:
        unknown_job = run_memory_job_once(
            session,
            "integration-worker",
            ["integration.unknown"],
        )
        assert unknown_job is not None
        assert unknown_job.status == "failed"
        assert "unknown job type" in unknown_job.payload_json["last_error"]
    unknown_factory.kw["bind"].dispose()

    cli_job_response = client.post(
        "/v1/jobs",
        json={
            "job_type": "compiled_block.upsert",
            "payload": {
                "context": context,
                "block": {
                    "block_scope": "visible_to_family",
                    "family_id": family_id,
                    "content": "compiled integration block via cli",
                    "source_version": 2,
                },
            },
        },
    )
    cli_job_response.raise_for_status()
    cli_job_id = cli_job_response.json()["id"]
    monkeypatch.setenv("AKASHA_DATABASE_URL", os.environ["AKASHA_TEST_DATABASE_URL"])
    cli_result = runner.invoke(
        cli_app,
        [
            "work",
            "--worker-id",
            "integration-cli",
            "--job-type",
            "compiled_block.upsert",
            "--max-jobs",
            "1",
        ],
    )
    assert cli_result.exit_code == 0
    assert f"{cli_job_id} compiled_block.upsert completed" in cli_result.output

    remember_response = client.post(
        "/v1/memories",
        json={
            "context": context,
            "memory": {
                "owner_person_id": person["id"],
                "family_id": family_id,
                "platform": "discord",
                "memory_type": "semantic_fact",
                "content": marker,
                "visibility": "visible_to_family",
                "context_id": "family-channel",
            },
        },
    )
    remember_response.raise_for_status()
    memory_id = remember_response.json()["memory"]["id"]

    other_memory_response = client.post(
        "/v1/memories",
        json={
            "context": context,
            "memory": {
                "owner_person_id": person["id"],
                "family_id": family_id,
                "platform": "discord",
                "memory_type": "semantic_fact",
                "content": f"{marker} contradictory detail",
                "visibility": "visible_to_family",
                "context_id": "family-channel",
            },
        },
    )
    other_memory_response.raise_for_status()
    other_memory_id = other_memory_response.json()["memory"]["id"]

    private_memory_response = client.post(
        "/v1/memories",
        json={
            "context": private_context,
            "memory": {
                "owner_person_id": person["id"],
                "family_id": family_id,
                "platform": "discord",
                "memory_type": "semantic_fact",
                "content": f"{marker} private detail",
                "visibility": "private_to_person",
                "context_id": "dm-channel",
            },
        },
    )
    private_memory_response.raise_for_status()
    private_memory_id = private_memory_response.json()["memory"]["id"]

    audit_response = client.post(
        "/v1/audit-log/list",
        json={"action": "memory_created", "memory_id": memory_id, "limit": 5},
    )
    audit_response.raise_for_status()
    audit_entries = audit_response.json()
    assert len(audit_entries) == 1
    assert audit_entries[0]["memory_id"] == memory_id

    entity_response = client.post(
        "/v1/graph/entities",
        json={
            "context": context,
            "entity_type": "person",
            "canonical_name": "Integration User",
            "family_id": family_id,
            "aliases": ["Test User"],
        },
    )
    entity_response.raise_for_status()
    entity_id = entity_response.json()["id"]

    other_entity_response = client.post(
        "/v1/graph/entities",
        json={
            "context": context,
            "entity_type": "topic",
            "canonical_name": "Integration Topic",
            "family_id": family_id,
        },
    )
    other_entity_response.raise_for_status()
    other_entity_id = other_entity_response.json()["id"]

    blocked_entity_response = client.post(
        "/v1/graph/entities",
        json={
            "context": context,
            "entity_type": "person",
            "canonical_name": "Other Family",
            "family_id": other_family_id,
        },
    )
    assert blocked_entity_response.status_code == 403

    other_family_entity_response = client.post(
        "/v1/graph/entities",
        json={
            "context": other_context,
            "entity_type": "person",
            "canonical_name": "Other Family Entity",
            "family_id": other_family_id,
        },
    )
    other_family_entity_response.raise_for_status()
    other_family_entity_id = other_family_entity_response.json()["id"]

    mention_response = client.post(
        "/v1/graph/mentions",
        json={"context": context, "entity_id": entity_id, "memory_id": memory_id},
    )
    mention_response.raise_for_status()

    other_mention_response = client.post(
        "/v1/graph/mentions",
        json={"context": context, "entity_id": other_entity_id, "memory_id": other_memory_id},
    )
    other_mention_response.raise_for_status()

    private_mention_response = client.post(
        "/v1/graph/mentions",
        json={"context": private_context, "entity_id": entity_id, "memory_id": private_memory_id},
    )
    private_mention_response.raise_for_status()

    relationship_response = client.post(
        "/v1/graph/relationships",
        json={
            "context": context,
            "subject_entity_id": entity_id,
            "predicate": "related_to",
            "object_entity_id": other_entity_id,
            "source_memory_id": memory_id,
            "confidence": 0.9,
        },
    )
    relationship_response.raise_for_status()

    literal_relationship_response = client.post(
        "/v1/graph/relationships",
        json={
            "context": context,
            "subject_entity_id": entity_id,
            "predicate": "has_note",
            "object_value": "literal relationship value",
            "source_memory_id": memory_id,
        },
    )
    literal_relationship_response.raise_for_status()
    assert literal_relationship_response.json()["object_value"] == "literal relationship value"

    expired_relationship_response = client.post(
        "/v1/graph/relationships",
        json={
            "context": context,
            "subject_entity_id": entity_id,
            "predicate": "expired_link",
            "object_entity_id": other_entity_id,
            "source_memory_id": memory_id,
            "valid_until": (datetime.now(UTC) - timedelta(seconds=1)).isoformat(),
        },
    )
    expired_relationship_response.raise_for_status()

    relationship_search_response = client.post(
        "/v1/graph/relationships/search",
        json={"context": context, "entity_id": entity_id},
    )
    relationship_search_response.raise_for_status()
    relationship_predicates = {
        relationship["predicate"] for relationship in relationship_search_response.json()
    }
    assert relationship_predicates == {"related_to", "has_note"}

    entity_alias_search_response = client.post(
        "/v1/graph/entities/search",
        json={"context": context, "query": "test user"},
    )
    entity_alias_search_response.raise_for_status()
    assert [entity["id"] for entity in entity_alias_search_response.json()] == [entity_id]

    blocked_graph_search_response = client.post(
        "/v1/memories/search",
        json={"context": context, "graph_entity_ids": [other_family_entity_id], "limit": 5},
    )
    assert blocked_graph_search_response.status_code == 403

    monkeypatch.setenv("AKASHA_DATABASE_URL", os.environ["AKASHA_TEST_DATABASE_URL"])
    mcp_relationship_response = mcp_server.memory_graph_search_relationships(
        {"context": context, "entity_id": entity_id}
    )
    assert "error" not in mcp_relationship_response
    assert len(mcp_relationship_response["relationships"]) == 2

    allowed_response = client.post(
        "/v1/memories/search",
        json={"context": context, "query": marker, "limit": 5},
    )
    allowed_response.raise_for_status()
    assert len(allowed_response.json()["memories"]) == 2

    lexical_response = client.post(
        "/v1/memories/search",
        json={"context": context, "query": f"{marker} detail", "limit": 2},
    )
    lexical_response.raise_for_status()
    lexical_memories = lexical_response.json()["memories"]
    assert [memory["id"] for memory in lexical_memories] == [other_memory_id, memory_id]

    candidate_phrase = f"candidate {uuid4()} prefers green tea"
    episode_response = client.post(
        "/v1/episodes",
        json={
            "actor_person_id": person["id"],
            "platform": "discord",
            "context_id": "family-channel",
            "source_ref": f"candidate-{marker}",
            "content": f"Remember: {candidate_phrase}",
        },
    )
    episode_response.raise_for_status()
    episode_id = episode_response.json()["id"]

    candidate_job_response = client.post(
        "/v1/jobs",
        json={
            "job_type": "memory_candidates.extract",
            "payload": {"context": context, "episode_id": episode_id, "limit": 5},
            "idempotency_key": f"candidate-{marker}",
        },
    )
    candidate_job_response.raise_for_status()
    candidate_factory = make_session_factory(
        Settings(database_url=os.environ["AKASHA_TEST_DATABASE_URL"])
    )
    with session_scope(candidate_factory) as session:
        candidate_job = run_memory_job_once(
            session,
            "integration-worker",
            ["memory_candidates.extract"],
        )
        assert candidate_job is not None
        assert candidate_job.status == "completed"
    candidate_factory.kw["bind"].dispose()

    duplicate_candidate_job_response = client.post(
        "/v1/jobs",
        json={
            "job_type": "memory_candidates.extract",
            "payload": {"context": context, "episode_id": episode_id, "limit": 5},
            "idempotency_key": f"candidate-duplicate-{marker}",
        },
    )
    duplicate_candidate_job_response.raise_for_status()
    duplicate_candidate_factory = make_session_factory(
        Settings(database_url=os.environ["AKASHA_TEST_DATABASE_URL"])
    )
    with session_scope(duplicate_candidate_factory) as session:
        duplicate_candidate_job = run_memory_job_once(
            session,
            "integration-worker",
            ["memory_candidates.extract"],
        )
        assert duplicate_candidate_job is not None
        assert duplicate_candidate_job.status == "completed"
    duplicate_candidate_factory.kw["bind"].dispose()

    candidate_list_response = client.post(
        "/v1/memory-candidates/list",
        json={"context": context, "status": "pending", "limit": 5},
    )
    candidate_list_response.raise_for_status()
    matching_candidates = [
        candidate
        for candidate in candidate_list_response.json()
        if candidate["content"] == candidate_phrase
    ]
    assert len(matching_candidates) == 1
    candidate = matching_candidates[0]
    assert candidate["content"] == candidate_phrase
    assert candidate["visibility"] == "visible_to_family"

    approve_candidate_response = client.post(
        f"/v1/memory-candidates/{candidate['id']}/approve",
        json={"context": context, "reason": "integration approved"},
    )
    approve_candidate_response.raise_for_status()
    approved_candidate = approve_candidate_response.json()
    assert approved_candidate["status"] == "approved"
    assert approved_candidate["approved_memory_id"] is not None

    candidate_memory_search_response = client.post(
        "/v1/memories/search",
        json={"context": context, "query": candidate_phrase, "limit": 5},
    )
    candidate_memory_search_response.raise_for_status()
    assert candidate_memory_search_response.json()["memories"][0]["id"] == approved_candidate[
        "approved_memory_id"
    ]

    mcp_response = mcp_server.memory_search(
        {"context": context, "query": marker, "limit": 5}
    )
    assert "error" not in mcp_response
    assert len(mcp_response["memories"]) == 2

    graph_search_response = client.post(
        "/v1/memories/search",
        json={"context": context, "graph_entity_ids": [entity_id], "graph_depth": 1, "limit": 5},
    )
    graph_search_response.raise_for_status()
    graph_memory_ids = {memory["id"] for memory in graph_search_response.json()["memories"]}
    assert graph_memory_ids == {memory_id, other_memory_id}
    assert private_memory_id not in graph_memory_ids

    graph_query_search_response = client.post(
        "/v1/memories/search",
        json={"context": context, "graph_query": "test user", "graph_depth": 1, "limit": 5},
    )
    graph_query_search_response.raise_for_status()
    graph_query_memory_ids = {
        memory["id"] for memory in graph_query_search_response.json()["memories"]
    }
    assert graph_query_memory_ids == {memory_id, other_memory_id}

    missing_graph_query_response = client.post(
        "/v1/memories/search",
        json={"context": context, "graph_query": "missing entity", "limit": 5},
    )
    missing_graph_query_response.raise_for_status()
    assert missing_graph_query_response.json()["memories"] == []

    cross_family_graph_query_response = client.post(
        "/v1/memories/search",
        json={"context": context, "graph_query": "Other Family Entity", "limit": 5},
    )
    cross_family_graph_query_response.raise_for_status()
    assert cross_family_graph_query_response.json()["memories"] == []

    graph_depth_zero_response = client.post(
        "/v1/memories/search",
        json={"context": context, "graph_entity_ids": [entity_id], "graph_depth": 0, "limit": 5},
    )
    graph_depth_zero_response.raise_for_status()
    graph_depth_zero_ids = {
        memory["id"] for memory in graph_depth_zero_response.json()["memories"]
    }
    assert graph_depth_zero_ids == {memory_id}

    graph_prompt_response = client.post(
        "/v1/prompt-packet",
        json={
            "context": context,
            "graph_entity_ids": [entity_id],
            "graph_depth": 1,
            "memory_limit": 5,
        },
    )
    graph_prompt_response.raise_for_status()
    graph_prompt_memory_ids = {
        memory["id"] for memory in graph_prompt_response.json()["memories"]
    }
    assert graph_prompt_memory_ids == {memory_id, other_memory_id}

    graph_query_prompt_response = client.post(
        "/v1/prompt-packet",
        json={
            "context": context,
            "graph_query": "test user",
            "graph_depth": 1,
            "memory_limit": 5,
        },
    )
    graph_query_prompt_response.raise_for_status()
    graph_query_prompt_memory_ids = {
        memory["id"] for memory in graph_query_prompt_response.json()["memories"]
    }
    assert graph_query_prompt_memory_ids == {memory_id, other_memory_id}

    embedding_response = client.post(
        "/v1/memory-embeddings",
        json={
            "context": context,
            "memory_id": memory_id,
            "embedding_model_id": "test-model",
            "embedding": [0.1, 0.2, 0.3],
        },
    )
    embedding_response.raise_for_status()
    assert embedding_response.json()["dimensions"] == 3
    assert "embedding" not in embedding_response.json()

    other_embedding_response = client.post(
        "/v1/memory-embeddings",
        json={
            "context": context,
            "memory_id": other_memory_id,
            "embedding_model_id": "test-model",
            "embedding": [0.9, 0.9, 0.9],
        },
    )
    other_embedding_response.raise_for_status()

    embedding_list_response = client.post(
        "/v1/memory-embeddings/list",
        json={"context": context, "memory_id": memory_id},
    )
    embedding_list_response.raise_for_status()
    assert len(embedding_list_response.json()) == 1

    embedding_job_response = client.post(
        "/v1/jobs",
        json={
            "job_type": "memory_embedding.upsert",
            "payload": {
                "context": context,
                "memory_id": other_memory_id,
                "embedding_model_id": "worker-model",
                "embedding": [0.3, 0.2, 0.1],
            },
            "idempotency_key": f"embedding-{marker}",
        },
    )
    embedding_job_response.raise_for_status()
    embedding_factory = make_session_factory(
        Settings(database_url=os.environ["AKASHA_TEST_DATABASE_URL"])
    )
    with session_scope(embedding_factory) as session:
        embedding_job = run_memory_job_once(
            session,
            "integration-worker",
            ["memory_embedding.upsert"],
        )
        assert embedding_job is not None
        assert embedding_job.status == "completed"
    embedding_factory.kw["bind"].dispose()

    worker_embedding_list_response = client.post(
        "/v1/memory-embeddings/list",
        json={"context": context, "memory_id": other_memory_id},
    )
    worker_embedding_list_response.raise_for_status()
    assert [
        embedding["embedding_model_id"]
        for embedding in worker_embedding_list_response.json()
    ][0] == "worker-model"

    worker_vector_search_response = client.post(
        "/v1/memories/search",
        json={
            "context": context,
            "embedding_model_id": "worker-model",
            "query_embedding": [0.31, 0.19, 0.11],
            "limit": 2,
        },
    )
    worker_vector_search_response.raise_for_status()
    worker_vector_memories = worker_vector_search_response.json()["memories"]
    assert [memory["id"] for memory in worker_vector_memories] == [other_memory_id]

    generated_embedding_model = f"generated-model-{marker}"
    generated_embedding_job_response = client.post(
        "/v1/jobs",
        json={
            "job_type": "memory_embedding.generate",
            "payload": {
                "context": context,
                "memory_id": memory_id,
            },
            "idempotency_key": f"generated-embedding-{marker}",
        },
    )
    generated_embedding_job_response.raise_for_status()
    generated_embedding_factory = make_session_factory(
        Settings(database_url=os.environ["AKASHA_TEST_DATABASE_URL"])
    )
    with session_scope(generated_embedding_factory) as session:
        generated_embedding_job = run_memory_job_once(
            session,
            "integration-worker",
            ["memory_embedding.generate"],
            embedding_generator=HashEmbeddingGenerator(
                model_id=generated_embedding_model,
                dimensions=8,
            ),
        )
        assert generated_embedding_job is not None
        assert generated_embedding_job.status == "completed"
    generated_embedding_factory.kw["bind"].dispose()

    generated_embedding_list_response = client.post(
        "/v1/memory-embeddings/list",
        json={"context": context, "memory_id": memory_id},
    )
    generated_embedding_list_response.raise_for_status()
    generated_embeddings = generated_embedding_list_response.json()
    generated_embedding = next(
        embedding
        for embedding in generated_embeddings
        if embedding["embedding_model_id"] == generated_embedding_model
    )
    assert generated_embedding["dimensions"] == 8

    vector_search_response = client.post(
        "/v1/memories/search",
        json={
            "context": context,
            "embedding_model_id": "test-model",
            "query_embedding": [0.1, 0.2, 0.31],
            "limit": 2,
        },
    )
    vector_search_response.raise_for_status()
    vector_memories = vector_search_response.json()["memories"]
    assert [memory["id"] for memory in vector_memories] == [memory_id, other_memory_id]

    conflict_response = client.post(
        "/v1/memory-conflicts",
        json={
            "context": context,
            "memory_id": memory_id,
            "conflicts_with_memory_id": other_memory_id,
            "reason": "integration conflict",
        },
    )
    conflict_response.raise_for_status()
    conflict_id = conflict_response.json()["id"]

    duplicate_conflict_response = client.post(
        "/v1/memory-conflicts",
        json={
            "context": context,
            "memory_id": other_memory_id,
            "conflicts_with_memory_id": memory_id,
            "reason": "duplicate",
        },
    )
    assert duplicate_conflict_response.status_code == 409

    resolved_conflict_response = client.post(
        f"/v1/memory-conflicts/{conflict_id}/resolve",
        json={"context": context, "status": "dismissed", "reason": "test resolved"},
    )
    resolved_conflict_response.raise_for_status()
    assert resolved_conflict_response.json()["status"] == "dismissed"

    supersede_conflict_response = client.post(
        "/v1/memory-conflicts",
        json={
            "context": context,
            "memory_id": memory_id,
            "conflicts_with_memory_id": other_memory_id,
            "reason": "integration supersede conflict",
        },
    )
    supersede_conflict_response.raise_for_status()
    supersede_conflict_id = supersede_conflict_response.json()["id"]

    supersede_resolution_response = client.post(
        f"/v1/memory-conflicts/{supersede_conflict_id}/resolve",
        json={
            "context": context,
            "status": "resolved",
            "resolution_action": "supersede",
            "target_memory_id": other_memory_id,
            "replacement_memory_id": memory_id,
            "reason": "newer memory wins",
        },
    )
    supersede_resolution_response.raise_for_status()
    assert supersede_resolution_response.json()["status"] == "resolved"
    with engine.begin() as connection:
        superseded_row = connection.execute(
            text(
                """
                SELECT status, superseded_by_id
                FROM memories
                WHERE id = :memory_id
                """
            ),
            {"memory_id": other_memory_id},
        ).one()
        replacement_row = connection.execute(
            text(
                """
                SELECT supersedes_id
                FROM memories
                WHERE id = :memory_id
                """
            ),
            {"memory_id": memory_id},
        ).one()
    assert superseded_row.status == "deprecated"
    assert str(superseded_row.superseded_by_id) == memory_id
    assert str(replacement_row.supersedes_id) == other_memory_id

    superseded_search_response = client.post(
        "/v1/memories/search",
        json={"context": context, "query": marker, "limit": 20},
    )
    superseded_search_response.raise_for_status()
    superseded_search_ids = {
        memory["id"] for memory in superseded_search_response.json()["memories"]
    }
    assert memory_id in superseded_search_ids
    assert other_memory_id not in superseded_search_ids

    reconciliation_audit_response = client.post(
        "/v1/audit-log/list",
        json={"action": "memory_reconciled", "memory_id": other_memory_id, "limit": 5},
    )
    reconciliation_audit_response.raise_for_status()
    reconciliation_audit_entries = reconciliation_audit_response.json()
    assert len(reconciliation_audit_entries) == 1
    reconciliation_metadata = reconciliation_audit_entries[0]["metadata_json"]
    assert reconciliation_metadata["conflict_id"] == supersede_conflict_id
    assert reconciliation_metadata["resolution_action"] == "supersede"
    assert reconciliation_metadata["previous_status"] == "active"
    assert reconciliation_metadata["new_status"] == "deprecated"
    assert reconciliation_metadata["replacement_memory_id"] == memory_id

    with pytest.raises(Exception, match="ck_memory_conflicts_status"):
        with engine.begin() as connection:
            connection.execute(
                text(
                    """
                    UPDATE memory_conflicts
                    SET status = 'not-a-status'
                    WHERE id = :conflict_id
                    """
                ),
                {"conflict_id": conflict_id},
            )

    expired_marker = f"{marker} retention-expired"
    expiring_memory_response = client.post(
        "/v1/memories",
        json={
            "context": context,
            "memory": {
                "owner_person_id": person["id"],
                "family_id": family_id,
                "platform": "discord",
                "memory_type": "semantic_fact",
                "content": expired_marker,
                "visibility": "visible_to_family",
                "context_id": "family-channel",
                "expires_at": (datetime.now(UTC) - timedelta(seconds=1)).isoformat(),
            },
        },
    )
    expiring_memory_response.raise_for_status()
    expiring_memory_id = expiring_memory_response.json()["memory"]["id"]

    expiry_job_response = client.post(
        "/v1/jobs",
        json={
            "job_type": "memory.expire_due",
            "payload": {"limit": 10},
            "idempotency_key": f"expire-{marker}",
        },
    )
    expiry_job_response.raise_for_status()
    expiry_factory = make_session_factory(
        Settings(database_url=os.environ["AKASHA_TEST_DATABASE_URL"])
    )
    with session_scope(expiry_factory) as session:
        expiry_job = run_memory_job_once(
            session,
            "integration-worker",
            ["memory.expire_due"],
        )
        assert expiry_job is not None
        assert expiry_job.status == "completed"
    expiry_factory.kw["bind"].dispose()

    expired_search_response = client.post(
        "/v1/memories/search",
        json={"context": context, "query": "retention-expired", "limit": 5},
    )
    expired_search_response.raise_for_status()
    assert expired_search_response.json()["memories"] == []
    with engine.begin() as connection:
        assert (
            connection.scalar(
                text("SELECT status FROM memories WHERE id = :memory_id"),
                {"memory_id": expiring_memory_id},
            )
            == "expired"
        )

    expiry_audit_response = client.post(
        "/v1/audit-log/list",
        json={"action": "memory_expired", "memory_id": expiring_memory_id, "limit": 5},
    )
    expiry_audit_response.raise_for_status()
    expiry_audit_entries = expiry_audit_response.json()
    assert len(expiry_audit_entries) == 1
    assert expiry_audit_entries[0]["caller_agent"] == "akasha_worker"

    invalidated_prompt_response = client.post(
        "/v1/prompt-packet",
        json={"context": context, "memory_limit": 0, "block_limit": 5},
    )
    invalidated_prompt_response.raise_for_status()
    assert invalidated_prompt_response.json()["blocks"] == []

    deny_response = client.post(
        "/v1/access-policies",
        json={
            "subject_agent": "hermes",
            "actor_person_id": person["id"],
            "context_type": "family_channel",
            "memory_scope": "visible_to_family",
            "memory_type": "any",
            "decision": "deny",
            "reason": "integration deny policy",
        },
    )
    deny_response.raise_for_status()

    denied_by_policy_response = client.post(
        "/v1/memories/search",
        json={"context": context, "query": marker, "limit": 5},
    )
    denied_by_policy_response.raise_for_status()
    assert denied_by_policy_response.json()["memories"] == []

    blocked_context = dict(context, family_id=other_family_id, context_id="other-channel")
    blocked_response = client.post(
        "/v1/memories/search",
        json={"context": blocked_context, "query": marker, "limit": 5},
    )
    blocked_response.raise_for_status()
    assert blocked_response.json()["memories"] == []


def test_strict_context_validation_checks_identity_and_context_in_postgres():
    settings = Settings(
        database_url=os.environ["AKASHA_TEST_DATABASE_URL"],
        strict_context_validation=True,
    )
    client = TestClient(create_app(settings))
    marker = f"akasha-strict-{uuid4()}"

    family_response = client.post(
        "/v1/families", json={"display_name": f"Strict Family {marker}"}
    )
    family_response.raise_for_status()
    family_id = family_response.json()["id"]

    other_family_response = client.post(
        "/v1/families", json={"display_name": f"Strict Other Family {marker}"}
    )
    other_family_response.raise_for_status()
    other_family_id = other_family_response.json()["id"]

    person_response = client.post(
        "/v1/persons",
        json={"display_name": f"Strict User {marker}", "family_id": family_id},
    )
    person_response.raise_for_status()
    person_id = person_response.json()["id"]

    identity_response = client.post(
        "/v1/person-identities",
        json={
            "person_id": person_id,
            "platform": "discord",
            "platform_user_id": f"discord-{marker}",
        },
    )
    identity_response.raise_for_status()

    context_response = client.put(
        "/v1/conversation-contexts",
        json={
            "platform": "discord",
            "context_id": f"family-channel-{marker}",
            "context_type": "family_channel",
            "family_id": family_id,
            "display_name": "Strict Family Channel",
        },
    )
    context_response.raise_for_status()

    context = {
        "caller_agent": "hermes",
        "persona": "nanami",
        "platform": "discord",
        "platform_user_id": f"discord-{marker}",
        "actor_person_id": person_id,
        "family_id": family_id,
        "surface_context": "family_channel",
        "context_id": f"family-channel-{marker}",
        "purpose": "chat",
    }

    allowed_response = client.post(
        "/v1/memories/search",
        json={"context": context, "query": marker, "limit": 5},
    )
    allowed_response.raise_for_status()

    missing_identity_response = client.post(
        "/v1/memories/search",
        json={"context": dict(context, platform_user_id=None), "query": marker, "limit": 5},
    )
    assert missing_identity_response.status_code == 403
    assert missing_identity_response.json()["detail"] == (
        "platform_user_id is required for non-CLI actor contexts"
    )

    mismatched_family_response = client.post(
        "/v1/memories/search",
        json={"context": dict(context, family_id=other_family_id), "query": marker, "limit": 5},
    )
    assert mismatched_family_response.status_code == 403
    assert mismatched_family_response.json()["detail"] == (
        "actor person does not belong to context family"
    )

    unknown_context_response = client.post(
        "/v1/memories/search",
        json={
            "context": dict(context, context_id=f"unknown-channel-{marker}"),
            "query": marker,
            "limit": 5,
        },
    )
    assert unknown_context_response.status_code == 403
    assert unknown_context_response.json()["detail"] == "conversation context not found"


def test_private_salient_memory_does_not_affect_family_context_in_postgres():
    """Phase 1 acceptance: a private-DM affect/salient memory (and a private-scope
    persona mood) must not change family-context recall, ordering, or surfacing."""
    from akasha.enums import (
        CallerAgent,
        MemoryType,
        Persona,
        Platform,
        Purpose,
        SourceKind,
        SurfaceContext,
        Visibility,
    )
    from akasha.models import now_utc
    from akasha.schemas import (
        ContextEnvelope,
        ConversationContextCreate,
        FamilyCreate,
        MemoryCreate,
        PersonaMoodReinforce,
        PersonCreate,
        PersonIdentityCreate,
        SalienceSurfaceRequest,
        SearchRequest,
    )
    from akasha.service import (
        create_family,
        create_person,
        create_person_identity,
        reinforce_persona_mood,
        remember_memory,
        search_memories,
        surface_salient_memories,
        upsert_conversation_context,
    )

    factory = make_session_factory(Settings(database_url=os.environ["AKASHA_TEST_DATABASE_URL"]))
    marker = uuid4().hex[:8]
    channel_id = f"fam-acc-{marker}"

    with session_scope(factory) as session:
        family = create_family(session, FamilyCreate(display_name=f"acc-{marker}"))
        person = create_person(
            session, PersonCreate(display_name=f"A-{marker}", family_id=family.id)
        )
        create_person_identity(
            session,
            PersonIdentityCreate(
                person_id=person.id, platform=Platform.DISCORD, platform_user_id=f"u-{marker}"
            ),
        )
        upsert_conversation_context(
            session,
            ConversationContextCreate(
                platform=Platform.DISCORD,
                context_id=channel_id,
                context_type=SurfaceContext.FAMILY_CHANNEL,
                family_id=family.id,
            ),
        )

        family_ctx = ContextEnvelope(
            caller_agent=CallerAgent.HERMES,
            persona=Persona.NANAMI,
            platform=Platform.DISCORD,
            actor_person_id=person.id,
            family_id=family.id,
            surface_context=SurfaceContext.FAMILY_CHANNEL,
            context_id=channel_id,
            purpose=Purpose.CHAT,
        )
        private_ctx = ContextEnvelope(
            caller_agent=CallerAgent.HERMES,
            persona=Persona.NANAMI,
            platform=Platform.DISCORD,
            actor_person_id=person.id,
            family_id=family.id,
            surface_context=SurfaceContext.DISCORD_DM,
            context_id=f"dm-{marker}",
            purpose=Purpose.CHAT,
        )

        def _family_memory(content, importance, salience):
            return remember_memory(
                session,
                family_ctx,
                MemoryCreate(
                    family_id=family.id,
                    platform=Platform.DISCORD,
                    memory_type=MemoryType.SEMANTIC_FACT,
                    content=content,
                    visibility=Visibility.VISIBLE_TO_FAMILY,
                    source=SourceKind.ASSERTED,
                    importance=importance,
                    salience_weight=salience,
                    valence=0.2,
                    last_reinforced_at=now_utc(),
                ),
            )

        m1 = _family_memory(f"family one {marker}", 0.9, 0.6)
        m2 = _family_memory(f"family two {marker}", 0.5, 0.3)
        session.flush()

        def family_search_ids():
            return [
                m.id
                for m in search_memories(session, SearchRequest(context=family_ctx, limit=20))
            ]

        def family_surface_ids():
            return [
                m.id
                for m in surface_salient_memories(
                    session, SalienceSurfaceRequest(context=family_ctx, limit=20)
                )
            ]

        baseline_search = family_search_ids()
        baseline_surface = family_surface_ids()
        assert m1.id in baseline_search and m2.id in baseline_search

        # Now introduce a highly salient PRIVATE memory + a private-scope mood.
        private_mem = remember_memory(
            session,
            private_ctx,
            MemoryCreate(
                owner_person_id=person.id,
                family_id=family.id,
                platform=Platform.DISCORD,
                memory_type=MemoryType.EPISODIC_EVENT,
                content=f"private charged {marker}",
                visibility=Visibility.PRIVATE_TO_PERSON,
                source=SourceKind.ASSERTED,
                importance=1.0,
                salience_weight=1.0,
                valence=1.0,
                unresolved=True,
                last_reinforced_at=now_utc(),
            ),
        )
        reinforce_persona_mood(
            session,
            PersonaMoodReinforce(
                context=private_ctx, source_memory_id=private_mem.id, valence_delta=0.9
            ),
        )
        session.flush()

        after_search = family_search_ids()
        after_surface = family_surface_ids()

        # The private memory is invisible in the family context, through every path.
        assert private_mem.id not in after_search
        assert private_mem.id not in after_surface
        # And it changes neither family recall membership/order nor surfacing.
        assert after_search == baseline_search
        assert after_surface == baseline_surface

        # Sanity: the owner DOES see the private memory surface in a private context.
        private_surface = [
            m.id
            for m in surface_salient_memories(
                session, SalienceSurfaceRequest(context=private_ctx, limit=20)
            )
        ]
        assert private_mem.id in private_surface

        # Mood leakage check at the data level: the private reinforcement must have
        # created only a private-scope mood row for this family — never a
        # family-visible one that could colour family-context tone.
        from sqlalchemy import select

        from akasha.models import PersonaMood

        moods = session.scalars(
            select(PersonaMood).where(PersonaMood.family_id == family.id)
        ).all()
        assert moods, "expected the private-scope mood row to exist"
        assert all(m.visibility == Visibility.PRIVATE_TO_PERSON.value for m in moods)
        assert all(m.owner_person_id == person.id for m in moods)

    factory.kw["bind"].dispose()


def test_claim_reclaims_running_job_with_null_locked_at():
    """FIX 2: claim_memory_job reclaims a 'running' job whose locked_at IS NULL."""
    database_url = os.environ["AKASHA_TEST_DATABASE_URL"]
    factory = make_session_factory(Settings(database_url=database_url))
    marker = f"akasha-null-lock-{uuid4()}"

    with session_scope(factory) as session:
        # Create a job
        job = MemoryJob(
            job_type="integration.echo",
            payload_json={"marker": marker},
            idempotency_key=f"null-lock-{marker}",
            run_after=now_utc(),
        )
        session.add(job)
        session.flush()
        job_id = job.id

    # Claim it with worker A — status becomes 'running', locked_at is set
    with session_scope(factory) as session:
        claimed = claim_memory_job(
            session,
            MemoryJobClaimRequest(worker_id="worker-a", job_types=["integration.echo"]),
        )
        assert claimed is not None
        assert claimed.status == "running"
        assert claimed.locked_at is not None
        assert claimed.locked_by == "worker-a"
        session.commit()

    # Simulate a crash/legacy corruption: set locked_at = NULL
    with session_scope(factory) as session:
        session.execute(
            text("UPDATE memory_jobs SET locked_at = NULL WHERE id = :jid"),
            {"jid": job_id},
        )
        session.commit()

    # Claim again with worker B — should reclaim despite locked_at IS NULL
    with session_scope(factory) as session:
        reclaimed = claim_memory_job(
            session,
            MemoryJobClaimRequest(worker_id="worker-b", job_types=["integration.echo"]),
        )
        assert reclaimed is not None
        assert reclaimed.id == job_id
        assert reclaimed.status == "running"
        assert reclaimed.locked_by == "worker-b"

    factory.kw["bind"].dispose()
