import hmac
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Annotated
from uuid import UUID

from fastapi import Depends, FastAPI, Header, HTTPException, status
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from akasha.db import make_session_factory, session_scope
from akasha.enums import Platform
from akasha.hindsight import HindsightConfig
from akasha.migrator import latest_migration_name
from akasha.schemas import (
    BeliefCandidateCreateRequest,
    BeliefCandidateDecisionRequest,
    BeliefCandidateListRequest,
    BeliefCandidateRead,
    BeliefListRequest,
    CompiledBlockRead,
    CompiledBlockUpsertRequest,
    ConversationContextCreate,
    ConversationContextRead,
    EpisodeCreate,
    EpisodeRead,
    FamilyCreate,
    FamilyRead,
    ForgetRequest,
    ForgetResponse,
    MemoryAccessPolicyCreate,
    MemoryAccessPolicyRead,
    MemoryAuditLogListRequest,
    MemoryAuditLogRead,
    MemoryCandidateDecisionRequest,
    MemoryCandidateExtractRequest,
    MemoryCandidateListRequest,
    MemoryCandidateRead,
    MemoryConflictCreate,
    MemoryConflictListRequest,
    MemoryConflictRead,
    MemoryConflictResolve,
    MemoryEmbeddingCreate,
    MemoryEmbeddingListRequest,
    MemoryEmbeddingRead,
    MemoryEntityCreate,
    MemoryEntityMentionCreate,
    MemoryEntityMentionRead,
    MemoryEntityRead,
    MemoryEntitySearchRequest,
    MemoryJobClaimRequest,
    MemoryJobCompleteRequest,
    MemoryJobCreate,
    MemoryJobFailRequest,
    MemoryJobRead,
    MemoryRelationshipCreate,
    MemoryRelationshipRead,
    MemoryRelationshipSearchRequest,
    PersonaMoodRead,
    PersonaMoodReinforce,
    PersonCreate,
    PersonIdentityCreate,
    PersonIdentityRead,
    PersonRead,
    PromptPacketRequest,
    PromptPacketResponse,
    RememberRequest,
    RememberResponse,
    ResolveIdentityResponse,
    SalienceSurfaceRequest,
    SearchRequest,
    SearchResponse,
    SentimentBeliefCandidateRead,
    SentimentBeliefRead,
    TemporaryAccessGrantCreate,
    TemporaryAccessGrantRead,
)
from akasha.service import (
    AffectParams,
    ConflictError,
    PolicyError,
    approve_belief_candidate,
    approve_memory_candidate,
    assert_belief,
    claim_memory_job,
    complete_memory_job,
    create_access_policy,
    create_episode,
    create_family,
    create_memory_conflict,
    create_memory_embedding,
    create_memory_entity_mention,
    create_memory_relationship,
    create_person,
    create_person_identity,
    create_temporary_grant,
    enqueue_memory_job,
    extract_memory_candidates,
    fail_memory_job,
    forget_memory,
    get_prompt_packet,
    list_access_policies,
    list_audit_logs,
    list_belief_candidates,
    list_beliefs,
    list_conversation_contexts,
    list_episodes,
    list_families,
    list_memory_candidates,
    list_memory_conflicts,
    list_memory_embeddings,
    list_persons,
    list_temporary_grants,
    record_denial,
    reinforce_persona_mood,
    reject_belief_candidate,
    reject_memory_candidate,
    remember_memory,
    resolve_memory_conflict,
    resolve_person_identity,
    search_memories,
    search_memory_entities,
    search_memory_relationships,
    surface_salient_memories,
    upsert_compiled_block,
    upsert_conversation_context,
    upsert_memory_entity,
    validate_context_envelope,
)
from akasha.settings import Settings


@dataclass(frozen=True)
class AuthenticatedAdapter:
    caller_agent: str | None = None


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    session_factory = make_session_factory(settings)
    affect_params = AffectParams.from_settings(settings)

    app = FastAPI(title="Akasha", version="0.1.0")

    @contextmanager
    def db_session() -> Iterator[Session]:
        with session_scope(app.state.session_factory) as session:
            yield session

    def get_db() -> Iterator[Session]:
        with db_session() as session:
            yield session

    app.state.session_factory = session_factory

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    def readyz() -> dict[str, str]:
        try:
            with db_session() as session:
                session.execute(text("SELECT 1"))
                latest_migration = latest_migration_name()
                applied = session.scalar(
                    text("SELECT 1 FROM schema_migrations WHERE version = :version"),
                    {"version": latest_migration},
                )
                if not applied:
                    raise HTTPException(
                        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                        detail=f"migration not applied: {latest_migration}",
                    )
        except HTTPException:
            raise
        except SQLAlchemyError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="database unavailable",
            ) from exc
        return {"status": "ready"}

    SessionDep = Annotated[Session, Depends(get_db)]
    AuthDep = Annotated[AuthenticatedAdapter, Depends(_api_key_auth(settings))]

    def validate_request_context(
        request,
        session: Session,
        auth: AuthenticatedAdapter,
        memory_id: UUID | None = None,
    ) -> None:
        context = getattr(request, "context", None)
        if context is None:
            return
        if auth.caller_agent and auth.caller_agent != getattr(
            context.caller_agent, "value", context.caller_agent
        ):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="api key is not authorized for caller_agent",
            )
        if not settings.strict_context_validation:
            return
        try:
            validate_context_envelope(session, context)
        except PolicyError as exc:
            record_denial(session, context, str(exc), memory_id=memory_id)
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc

    @app.post("/v1/families", response_model=FamilyRead, status_code=status.HTTP_201_CREATED)
    def create_family_route(
        request: FamilyCreate, session: SessionDep, _auth: AuthDep
    ) -> FamilyRead:
        return create_family(session, request)

    @app.get("/v1/families", response_model=list[FamilyRead])
    def list_families_route(session: SessionDep, _auth: AuthDep) -> list[FamilyRead]:
        return list_families(session)

    @app.post("/v1/persons", response_model=PersonRead, status_code=status.HTTP_201_CREATED)
    def create_person_route(
        request: PersonCreate, session: SessionDep, _auth: AuthDep
    ) -> PersonRead:
        try:
            return create_person(session, request)
        except KeyError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="family not found"
            ) from exc

    @app.get("/v1/persons", response_model=list[PersonRead])
    def list_persons_route(session: SessionDep, _auth: AuthDep) -> list[PersonRead]:
        return list_persons(session)

    @app.post(
        "/v1/person-identities",
        response_model=PersonIdentityRead,
        status_code=status.HTTP_201_CREATED,
    )
    def create_identity_route(
        request: PersonIdentityCreate, session: SessionDep, _auth: AuthDep
    ) -> PersonIdentityRead:
        try:
            return create_person_identity(session, request)
        except KeyError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="person not found"
            ) from exc
        except ConflictError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc

    @app.get("/v1/person-identities/resolve", response_model=ResolveIdentityResponse)
    def resolve_identity_route(
        platform: Platform, platform_user_id: str, session: SessionDep, _auth: AuthDep
    ) -> ResolveIdentityResponse:
        return ResolveIdentityResponse(
            person=resolve_person_identity(session, platform, platform_user_id)
        )

    @app.put("/v1/conversation-contexts", response_model=ConversationContextRead)
    def upsert_context_route(
        request: ConversationContextCreate, session: SessionDep, _auth: AuthDep
    ) -> ConversationContextRead:
        try:
            return upsert_conversation_context(session, request)
        except KeyError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="family not found"
            ) from exc

    @app.get("/v1/conversation-contexts", response_model=list[ConversationContextRead])
    def list_contexts_route(
        session: SessionDep, _auth: AuthDep
    ) -> list[ConversationContextRead]:
        return list_conversation_contexts(session)

    @app.post(
        "/v1/access-policies",
        response_model=MemoryAccessPolicyRead,
        status_code=status.HTTP_201_CREATED,
    )
    def create_access_policy_route(
        request: MemoryAccessPolicyCreate, session: SessionDep, _auth: AuthDep
    ) -> MemoryAccessPolicyRead:
        return create_access_policy(session, request)

    @app.get("/v1/access-policies", response_model=list[MemoryAccessPolicyRead])
    def list_access_policies_route(
        session: SessionDep, _auth: AuthDep
    ) -> list[MemoryAccessPolicyRead]:
        return list_access_policies(session)

    @app.post(
        "/v1/temporary-grants",
        response_model=TemporaryAccessGrantRead,
        status_code=status.HTTP_201_CREATED,
    )
    def create_temporary_grant_route(
        request: TemporaryAccessGrantCreate, session: SessionDep, _auth: AuthDep
    ) -> TemporaryAccessGrantRead:
        return create_temporary_grant(session, request)

    @app.get("/v1/temporary-grants", response_model=list[TemporaryAccessGrantRead])
    def list_temporary_grants_route(
        session: SessionDep, _auth: AuthDep
    ) -> list[TemporaryAccessGrantRead]:
        return list_temporary_grants(session)

    @app.post("/v1/audit-log/list", response_model=list[MemoryAuditLogRead])
    def list_audit_logs_route(
        request: MemoryAuditLogListRequest, session: SessionDep, _auth: AuthDep
    ) -> list[MemoryAuditLogRead]:
        return list_audit_logs(session, request)

    @app.post("/v1/graph/entities", response_model=MemoryEntityRead)
    def upsert_memory_entity_route(
        request: MemoryEntityCreate, session: SessionDep, _auth: AuthDep
    ) -> MemoryEntityRead:
        validate_request_context(request, session, _auth)
        try:
            return upsert_memory_entity(session, request)
        except KeyError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="not found") from exc
        except PolicyError as exc:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc

    @app.post("/v1/graph/entities/search", response_model=list[MemoryEntityRead])
    def search_memory_entities_route(
        request: MemoryEntitySearchRequest, session: SessionDep, _auth: AuthDep
    ) -> list[MemoryEntityRead]:
        validate_request_context(request, session, _auth)
        try:
            return search_memory_entities(session, request)
        except PolicyError as exc:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc

    @app.post(
        "/v1/graph/mentions",
        response_model=MemoryEntityMentionRead,
        status_code=status.HTTP_201_CREATED,
    )
    def create_memory_entity_mention_route(
        request: MemoryEntityMentionCreate, session: SessionDep, _auth: AuthDep
    ) -> MemoryEntityMentionRead:
        validate_request_context(request, session, _auth, memory_id=request.memory_id)
        try:
            return create_memory_entity_mention(session, request)
        except KeyError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="not found") from exc
        except PolicyError as exc:
            record_denial(session, request.context, str(exc), memory_id=request.memory_id)
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc

    @app.post(
        "/v1/graph/relationships",
        response_model=MemoryRelationshipRead,
        status_code=status.HTTP_201_CREATED,
    )
    def create_memory_relationship_route(
        request: MemoryRelationshipCreate, session: SessionDep, _auth: AuthDep
    ) -> MemoryRelationshipRead:
        validate_request_context(request, session, _auth, memory_id=request.source_memory_id)
        try:
            return create_memory_relationship(session, request)
        except KeyError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="not found") from exc
        except PolicyError as exc:
            record_denial(session, request.context, str(exc), memory_id=request.source_memory_id)
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc

    @app.post("/v1/graph/relationships/search", response_model=list[MemoryRelationshipRead])
    def search_memory_relationships_route(
        request: MemoryRelationshipSearchRequest, session: SessionDep, _auth: AuthDep
    ) -> list[MemoryRelationshipRead]:
        validate_request_context(request, session, _auth)
        try:
            return search_memory_relationships(session, request)
        except KeyError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="not found") from exc
        except PolicyError as exc:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc

    @app.post("/v1/jobs", response_model=MemoryJobRead, status_code=status.HTTP_201_CREATED)
    def enqueue_memory_job_route(
        request: MemoryJobCreate, session: SessionDep, _auth: AuthDep
    ) -> MemoryJobRead:
        return enqueue_memory_job(session, request)

    @app.post("/v1/jobs/claim", response_model=MemoryJobRead | None)
    def claim_memory_job_route(
        request: MemoryJobClaimRequest, session: SessionDep, _auth: AuthDep
    ) -> MemoryJobRead | None:
        return claim_memory_job(session, request)

    @app.post("/v1/jobs/{job_id}/complete", response_model=MemoryJobRead)
    def complete_memory_job_route(
        job_id: UUID,
        request: MemoryJobCompleteRequest,
        session: SessionDep,
        _auth: AuthDep,
    ) -> MemoryJobRead:
        try:
            return complete_memory_job(session, job_id, request.worker_id, request.lease_token)
        except KeyError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="not found") from exc
        except PolicyError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc

    @app.post("/v1/jobs/{job_id}/fail", response_model=MemoryJobRead)
    def fail_memory_job_route(
        job_id: UUID,
        request: MemoryJobFailRequest,
        session: SessionDep,
        _auth: AuthDep,
    ) -> MemoryJobRead:
        try:
            return fail_memory_job(session, job_id, request)
        except KeyError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="not found") from exc
        except PolicyError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc

    @app.post("/v1/episodes", response_model=EpisodeRead, status_code=status.HTTP_201_CREATED)
    def create_episode_route(
        request: EpisodeCreate, session: SessionDep, _auth: AuthDep
    ) -> EpisodeRead:
        try:
            return create_episode(session, request)
        except KeyError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="actor person not found"
            ) from exc

    @app.get("/v1/episodes", response_model=list[EpisodeRead])
    def list_episodes_route(
        session: SessionDep, _auth: AuthDep, limit: int = 100
    ) -> list[EpisodeRead]:
        return list_episodes(session, limit=limit)

    @app.put("/v1/compiled-blocks", response_model=CompiledBlockRead)
    def upsert_block_route(
        request: CompiledBlockUpsertRequest, session: SessionDep, _auth: AuthDep
    ) -> CompiledBlockRead:
        validate_request_context(request, session, _auth)
        try:
            return upsert_compiled_block(session, request.context, request.block)
        except PolicyError as exc:
            record_denial(session, request.context, str(exc))
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc

    @app.post("/v1/prompt-packet", response_model=PromptPacketResponse)
    def prompt_packet_route(
        request: PromptPacketRequest, session: SessionDep, _auth: AuthDep
    ) -> PromptPacketResponse:
        validate_request_context(request, session, _auth)
        blocks, memories, beliefs = get_prompt_packet(
            session, request,
            affect_params=affect_params,
            hindsight_config=HindsightConfig.from_settings(settings),
            settings=settings,
        )
        token_estimate = sum(block.token_estimate for block in blocks)
        token_estimate += sum(len(memory.content.split()) for memory in memories)
        return PromptPacketResponse(
            blocks=blocks,
            memories=memories,
            beliefs=[SentimentBeliefRead.model_validate(b) for b in beliefs],
            token_estimate=token_estimate,
        )

    @app.post("/v1/memories", response_model=RememberResponse, status_code=status.HTTP_201_CREATED)
    def remember(
        request: RememberRequest, session: SessionDep, _auth: AuthDep
    ) -> RememberResponse:
        validate_request_context(request, session, _auth)
        try:
            memory = remember_memory(
                session, request.context, request.memory,
                hindsight_config=HindsightConfig.from_settings(settings),
                belief_extraction_enabled=settings.belief_extraction_enabled,
            )
        except KeyError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="source episode not found"
            ) from exc
        except PolicyError as exc:
            record_denial(session, request.context, str(exc))
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
        return RememberResponse(memory=memory)

    @app.post(
        "/v1/memory-embeddings",
        response_model=MemoryEmbeddingRead,
        status_code=status.HTTP_201_CREATED,
    )
    def create_memory_embedding_route(
        request: MemoryEmbeddingCreate, session: SessionDep, _auth: AuthDep
    ) -> MemoryEmbeddingRead:
        validate_request_context(request, session, _auth, memory_id=request.memory_id)
        try:
            return create_memory_embedding(session, request)
        except KeyError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="not found") from exc
        except PolicyError as exc:
            record_denial(session, request.context, str(exc), memory_id=request.memory_id)
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc

    @app.post("/v1/memory-candidates/extract", response_model=list[MemoryCandidateRead])
    def extract_memory_candidates_route(
        request: MemoryCandidateExtractRequest, session: SessionDep, _auth: AuthDep
    ) -> list[MemoryCandidateRead]:
        validate_request_context(request, session, _auth)
        try:
            return extract_memory_candidates(session, request)
        except KeyError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="episode not found"
            ) from exc
        except PolicyError as exc:
            record_denial(session, request.context, str(exc))
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc

    @app.post("/v1/memory-candidates/list", response_model=list[MemoryCandidateRead])
    def list_memory_candidates_route(
        request: MemoryCandidateListRequest, session: SessionDep, _auth: AuthDep
    ) -> list[MemoryCandidateRead]:
        validate_request_context(request, session, _auth)
        return list_memory_candidates(session, request)

    @app.post("/v1/memory-candidates/{candidate_id}/approve", response_model=MemoryCandidateRead)
    def approve_memory_candidate_route(
        candidate_id: UUID,
        request: MemoryCandidateDecisionRequest,
        session: SessionDep,
        _auth: AuthDep,
    ) -> MemoryCandidateRead:
        validate_request_context(request, session, _auth)
        try:
            return approve_memory_candidate(session, candidate_id, request)
        except KeyError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="not found") from exc
        except ConflictError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
        except PolicyError as exc:
            record_denial(session, request.context, str(exc))
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc

    @app.post("/v1/memory-candidates/{candidate_id}/reject", response_model=MemoryCandidateRead)
    def reject_memory_candidate_route(
        candidate_id: UUID,
        request: MemoryCandidateDecisionRequest,
        session: SessionDep,
        _auth: AuthDep,
    ) -> MemoryCandidateRead:
        validate_request_context(request, session, _auth)
        try:
            return reject_memory_candidate(session, candidate_id, request)
        except KeyError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="not found") from exc
        except ConflictError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
        except PolicyError as exc:
            record_denial(session, request.context, str(exc))
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc

    @app.post("/v1/memory-embeddings/list", response_model=list[MemoryEmbeddingRead])
    def list_memory_embeddings_route(
        request: MemoryEmbeddingListRequest, session: SessionDep, _auth: AuthDep
    ) -> list[MemoryEmbeddingRead]:
        validate_request_context(request, session, _auth, memory_id=request.memory_id)
        try:
            return list_memory_embeddings(session, request.context, request.memory_id)
        except KeyError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="not found") from exc
        except PolicyError as exc:
            record_denial(session, request.context, str(exc), memory_id=request.memory_id)
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc

    @app.post(
        "/v1/memory-conflicts",
        response_model=MemoryConflictRead,
        status_code=status.HTTP_201_CREATED,
    )
    def create_memory_conflict_route(
        request: MemoryConflictCreate, session: SessionDep, _auth: AuthDep
    ) -> MemoryConflictRead:
        validate_request_context(request, session, _auth, memory_id=request.memory_id)
        try:
            return create_memory_conflict(session, request)
        except KeyError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="not found") from exc
        except ConflictError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
        except PolicyError as exc:
            record_denial(session, request.context, str(exc), memory_id=request.memory_id)
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc

    @app.post("/v1/memory-conflicts/list", response_model=list[MemoryConflictRead])
    def list_memory_conflicts_route(
        request: MemoryConflictListRequest, session: SessionDep, _auth: AuthDep
    ) -> list[MemoryConflictRead]:
        validate_request_context(request, session, _auth)
        return list_memory_conflicts(session, request.context, request.status)

    @app.post("/v1/memory-conflicts/{conflict_id}/resolve", response_model=MemoryConflictRead)
    def resolve_memory_conflict_route(
        conflict_id: UUID,
        request: MemoryConflictResolve,
        session: SessionDep,
        _auth: AuthDep,
    ) -> MemoryConflictRead:
        validate_request_context(request, session, _auth)
        try:
            return resolve_memory_conflict(session, conflict_id, request)
        except KeyError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="not found") from exc
        except PolicyError as exc:
            record_denial(session, request.context, str(exc))
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc

    @app.post("/v1/memories/search", response_model=SearchResponse)
    def search(request: SearchRequest, session: SessionDep, _auth: AuthDep) -> SearchResponse:
        validate_request_context(request, session, _auth)
        try:
            return SearchResponse(
                memories=search_memories(
                    session, request,
                    affect_params=affect_params,
                    hindsight_config=HindsightConfig.from_settings(settings),
                )
            )
        except KeyError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="not found") from exc
        except PolicyError as exc:
            record_denial(session, request.context, str(exc))
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc

    @app.post("/v1/memories/surface", response_model=SearchResponse)
    def surface(
        request: SalienceSurfaceRequest, session: SessionDep, _auth: AuthDep
    ) -> SearchResponse:
        validate_request_context(request, session, _auth)
        try:
            return SearchResponse(
                memories=surface_salient_memories(session, request, affect_params=affect_params)
            )
        except KeyError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="not found") from exc
        except PolicyError as exc:
            record_denial(session, request.context, str(exc))
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc

    @app.post("/v1/persona-mood/reinforce", response_model=PersonaMoodRead)
    def reinforce_mood(
        request: PersonaMoodReinforce, session: SessionDep, _auth: AuthDep
    ) -> PersonaMoodRead:
        validate_request_context(request, session, _auth)
        try:
            mood = reinforce_persona_mood(session, request, affect_params=affect_params)
            return PersonaMoodRead.model_validate(mood)
        except KeyError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="not found") from exc
        except PolicyError as exc:
            record_denial(session, request.context, str(exc))
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc

    @app.delete("/v1/memories/{memory_id}", response_model=ForgetResponse)
    def forget(
        memory_id: UUID,
        request: ForgetRequest,
        session: SessionDep,
        _auth: AuthDep,
    ) -> ForgetResponse:
        validate_request_context(request, session, _auth, memory_id=memory_id)
        try:
            memory = forget_memory(
                session, request.context, memory_id, request.reason,
                hindsight_config=HindsightConfig.from_settings(settings),
            )
        except KeyError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="not found") from exc
        except PolicyError as exc:
            record_denial(session, request.context, str(exc), memory_id=memory_id)
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
        return ForgetResponse(id=memory.id, status=memory.status)

    @app.post("/v1/memories/{memory_id}/forget", response_model=ForgetResponse)
    def forget_post(
        memory_id: UUID,
        request: ForgetRequest,
        session: SessionDep,
        _auth: AuthDep,
    ) -> ForgetResponse:
        return forget(memory_id, request, session, _auth)

    # ── belief-candidate routes ─────────────────────────────────────────────────

    @app.post(
        "/v1/belief-candidates/create",
        response_model=SentimentBeliefCandidateRead,
        status_code=status.HTTP_201_CREATED,
    )
    def create_belief_candidate_route(
        request: BeliefCandidateCreateRequest, session: SessionDep, _auth: AuthDep
    ) -> SentimentBeliefCandidateRead:
        validate_request_context(request, session, _auth)
        try:
            candidate = assert_belief(session, request, settings=settings)
            return SentimentBeliefCandidateRead.model_validate(candidate)
        except KeyError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="memory not found"
            ) from exc
        except PolicyError as exc:
            record_denial(session, request.context, str(exc))
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc

    @app.post(
        "/v1/belief-candidates/list",
        response_model=list[BeliefCandidateRead],
    )
    def list_belief_candidates_route(
        request: BeliefCandidateListRequest, session: SessionDep, _auth: AuthDep
    ) -> list[BeliefCandidateRead]:
        validate_request_context(request, session, _auth)
        try:
            candidates = list_belief_candidates(session, request)
            return [BeliefCandidateRead.model_validate(c) for c in candidates]
        except PolicyError as exc:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc

    @app.post(
        "/v1/belief-candidates/{candidate_id}/approve",
        response_model=SentimentBeliefRead,
    )
    def approve_belief_candidate_route(
        candidate_id: UUID,
        request: BeliefCandidateDecisionRequest,
        session: SessionDep,
        _auth: AuthDep,
    ) -> SentimentBeliefRead:
        validate_request_context(request, session, _auth)
        try:
            belief = approve_belief_candidate(session, candidate_id, request)
            return SentimentBeliefRead.model_validate(belief)
        except KeyError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="not found") from exc
        except ConflictError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
        except PolicyError as exc:
            record_denial(session, request.context, str(exc))
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc

    @app.post(
        "/v1/belief-candidates/{candidate_id}/reject",
        response_model=BeliefCandidateRead,
    )
    def reject_belief_candidate_route(
        candidate_id: UUID,
        request: BeliefCandidateDecisionRequest,
        session: SessionDep,
        _auth: AuthDep,
    ) -> BeliefCandidateRead:
        validate_request_context(request, session, _auth)
        try:
            candidate = reject_belief_candidate(session, candidate_id, request)
            return BeliefCandidateRead.model_validate(candidate)
        except KeyError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="not found") from exc
        except ConflictError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
        except PolicyError as exc:
            record_denial(session, request.context, str(exc))
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc

    @app.post("/v1/beliefs/list", response_model=list[SentimentBeliefRead])
    def list_beliefs_route(
        request: BeliefListRequest, session: SessionDep, _auth: AuthDep
    ) -> list[SentimentBeliefRead]:
        validate_request_context(request, session, _auth)
        try:
            beliefs = list_beliefs(
                session, request.context,
                settings=settings,
                subject_person_id=request.subject_person_id,
                object=request.object,
                aspect=request.aspect,
                limit=request.limit,
                as_of=request.as_of,
            )
            return [SentimentBeliefRead.model_validate(b) for b in beliefs]
        except PolicyError as exc:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc

    return app


def override_session_factory(app: FastAPI, factory: sessionmaker[Session]) -> None:
    app.state.session_factory = factory


def _api_key_auth(settings: Settings):
    api_keys = _configured_api_keys(settings)
    api_key_bindings = _configured_api_key_bindings(settings, api_keys)

    def dependency(
        authorization: str | None = Header(default=None),
        x_akasha_key: str | None = Header(default=None),
    ) -> AuthenticatedAdapter:
        if not api_keys:
            return AuthenticatedAdapter()
        presented_keys = []
        if authorization and authorization.startswith("Bearer "):
            presented_keys.append(authorization.removeprefix("Bearer ").strip())
        if x_akasha_key:
            presented_keys.append(x_akasha_key.strip())
        for presented_key in presented_keys:
            for api_key in api_keys:
                if _constant_time_equal(presented_key, api_key):
                    return AuthenticatedAdapter(caller_agent=api_key_bindings.get(api_key))
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="unauthorized")

    return dependency


def _configured_api_keys(settings: Settings) -> list[str]:
    keys = []
    if settings.api_key:
        keys.append(settings.api_key)
    parsed_keys = []
    if settings.api_keys:
        parsed_keys = [key.strip() for key in settings.api_keys.split(",") if key.strip()]
        keys.extend(parsed_keys)
    if settings.api_keys is not None and not parsed_keys and not settings.api_key:
        raise ValueError("api_keys is configured but contains no usable keys")
    return keys


def _configured_api_key_bindings(settings: Settings, api_keys: list[str]) -> dict[str, str]:
    if not settings.api_key_bindings:
        return {}
    configured_keys = set(api_keys)
    bindings = {}
    for item in settings.api_key_bindings.split(","):
        item = item.strip()
        if not item:
            continue
        key, separator, caller_agent = item.partition(":")
        key = key.strip()
        caller_agent = caller_agent.strip()
        if not separator or not key or not caller_agent:
            raise ValueError("api_key_bindings entries must use key:caller_agent")
        if key not in configured_keys:
            raise ValueError("api_key_bindings contains a key not present in api_key/api_keys")
        bindings[key] = caller_agent
    if not bindings:
        raise ValueError("api_key_bindings is configured but contains no usable bindings")
    return bindings


def _constant_time_equal(left: str, right: str) -> bool:
    return hmac.compare_digest(left.encode("utf-8"), right.encode("utf-8"))
