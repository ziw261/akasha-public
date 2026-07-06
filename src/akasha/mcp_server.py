from __future__ import annotations

import argparse
from collections.abc import Callable
from typing import Any
from uuid import UUID

from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel, ValidationError

from akasha.db import make_session_factory, session_scope
from akasha.hindsight import HindsightConfig
from akasha.schemas import (
    BeliefCandidateCreateRequest,
    BeliefCandidateDecisionRequest,
    BeliefCandidateListRequest,
    BeliefListRequest,
    CompiledBlockRead,
    ContextEnvelope,
    ForgetResponse,
    MemoryCandidateDecisionRequest,
    MemoryCandidateListRequest,
    MemoryCandidateRead,
    MemoryConflictListRequest,
    MemoryConflictRead,
    MemoryConflictResolve,
    MemoryEntityCreate,
    MemoryEntityMentionCreate,
    MemoryEntityMentionRead,
    MemoryEntityRead,
    MemoryEntitySearchRequest,
    MemoryRead,
    MemoryRelationshipCreate,
    MemoryRelationshipRead,
    MemoryRelationshipSearchRequest,
    MentalModelListRequest,
    MentalModelPinRequest,
    PersonaMoodRead,
    PersonaMoodReinforce,
    PromptPacketRequest,
    PromptPacketResponse,
    RememberRequest,
    ResolveIdentityResponse,
    SalienceSurfaceRequest,
    SearchRequest,
    SentimentBeliefCandidateRead,
    SentimentBeliefRead,
)
from akasha.service import (
    AffectParams,
    PolicyError,
    approve_belief_candidate,
    approve_memory_candidate,
    assert_belief,
    create_memory_entity_mention,
    create_memory_relationship,
    forget_memory,
    get_prompt_packet,
    list_belief_candidates,
    list_beliefs,
    list_memory_candidates,
    list_memory_conflicts,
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
    upsert_memory_entity,
)
from akasha.settings import Settings

mcp = FastMCP("akasha")


def _session_factory():
    return make_session_factory(Settings())


def _affect_params() -> AffectParams:
    return AffectParams.from_settings(Settings())


def _dump(model: BaseModel) -> dict[str, Any]:
    return model.model_dump(mode="json")


def _safe_call(func: Callable[..., dict[str, Any]]) -> dict[str, Any]:
    try:
        return func()
    except ValidationError as exc:
        return {"error": "validation_error", "details": exc.errors()}
    except PolicyError as exc:
        return {"error": "policy_denied", "message": str(exc)}
    except KeyError as exc:
        return {"error": "not_found", "id": str(exc)}
    except Exception as exc:
        return {"error": "unexpected_error", "message": str(exc)}


def _require_reconciliation_tools() -> None:
    if not Settings().reconciliation_review_tools_enabled:
        raise PolicyError("reconciliation review tools are disabled")


@mcp.tool()
def memory_remember(request: dict[str, Any]) -> dict[str, Any]:
    """Store one explicit memory. Request shape matches POST /v1/memories."""

    def run() -> dict[str, Any]:
        parsed = RememberRequest.model_validate(request)
        factory = _session_factory()
        with session_scope(factory) as session:
            try:
                memory = remember_memory(
                    session, parsed.context, parsed.memory,
                    hindsight_config=HindsightConfig.from_settings(Settings()),
                    belief_extraction_enabled=Settings().belief_extraction_enabled,
                )
            except PolicyError as exc:
                record_denial(session, parsed.context, str(exc))
                raise
            return {"memory": _dump(MemoryRead.model_validate(memory))}

    return _safe_call(run)


@mcp.tool()
def memory_search(request: dict[str, Any]) -> dict[str, Any]:
    """Search eligible memories. Request shape matches POST /v1/memories/search."""

    def run() -> dict[str, Any]:
        parsed = SearchRequest.model_validate(request)
        factory = _session_factory()
        with session_scope(factory) as session:
            memories = search_memories(
                session, parsed,
                affect_params=_affect_params(),
                hindsight_config=HindsightConfig.from_settings(Settings()),
            )
            return {"memories": [_dump(MemoryRead.model_validate(memory)) for memory in memories]}

    return _safe_call(run)


@mcp.tool()
def memory_reinforce_mood(request: dict[str, Any]) -> dict[str, Any]:
    """Reinforce the scoped persona mood from one eligible memory.

    Request shape matches POST /v1/persona-mood/reinforce.
    """

    def run() -> dict[str, Any]:
        parsed = PersonaMoodReinforce.model_validate(request)
        factory = _session_factory()
        with session_scope(factory) as session:
            try:
                mood = reinforce_persona_mood(session, parsed, affect_params=_affect_params())
            except PolicyError as exc:
                record_denial(session, parsed.context, str(exc))
                raise
            return _dump(PersonaMoodRead.model_validate(mood))

    return _safe_call(run)


@mcp.tool()
def memory_surface(request: dict[str, Any]) -> dict[str, Any]:
    """Surface charged/unfinished memories by salience. Eligible-only, capped.

    Request shape matches POST /v1/memories/surface.
    """

    def run() -> dict[str, Any]:
        parsed = SalienceSurfaceRequest.model_validate(request)
        factory = _session_factory()
        with session_scope(factory) as session:
            memories = surface_salient_memories(session, parsed, affect_params=_affect_params())
            return {"memories": [_dump(MemoryRead.model_validate(memory)) for memory in memories]}

    return _safe_call(run)


@mcp.tool()
def memory_forget(memory_id: str, request: dict[str, Any]) -> dict[str, Any]:
    """Forget one memory. Request shape matches POST /v1/memories/{id}/forget."""

    def run() -> dict[str, Any]:
        parsed_context = ContextEnvelope.model_validate(request["context"])
        reason = str(request["reason"])
        factory = _session_factory()
        with session_scope(factory) as session:
            try:
                memory = forget_memory(
                    session, parsed_context, UUID(memory_id), reason,
                    hindsight_config=HindsightConfig.from_settings(Settings()),
                )
            except PolicyError as exc:
                record_denial(session, parsed_context, str(exc), memory_id=UUID(memory_id))
                raise
            return _dump(ForgetResponse(id=memory.id, status=memory.status))

    return _safe_call(run)


@mcp.tool()
def memory_get_prompt_block(request: dict[str, Any]) -> dict[str, Any]:
    """Return compiled blocks plus eligible memories for prompt injection."""

    def run() -> dict[str, Any]:
        parsed = PromptPacketRequest.model_validate(request)
        factory = _session_factory()
        with session_scope(factory) as session:
            blocks, memories, beliefs = get_prompt_packet(
                session, parsed,
                affect_params=_affect_params(),
                hindsight_config=HindsightConfig.from_settings(Settings()),
                settings=Settings(),
            )
            token_estimate = sum(block.token_estimate for block in blocks)
            token_estimate += sum(len(memory.content.split()) for memory in memories)
            return _dump(
                PromptPacketResponse(
                    blocks=[CompiledBlockRead.model_validate(block) for block in blocks],
                    memories=[MemoryRead.model_validate(memory) for memory in memories],
                    beliefs=[SentimentBeliefRead.model_validate(b) for b in beliefs],
                    token_estimate=token_estimate,
                )
            )

    return _safe_call(run)


@mcp.tool()
def memory_resolve_identity(platform: str, platform_user_id: str) -> dict[str, Any]:
    """Resolve a platform identity to a canonical person."""

    def run() -> dict[str, Any]:
        factory = _session_factory()
        with session_scope(factory) as session:
            person = resolve_person_identity(session, platform, platform_user_id)
            return _dump(ResolveIdentityResponse(person=person))

    return _safe_call(run)


@mcp.tool()
def memory_graph_upsert_entity(request: dict[str, Any]) -> dict[str, Any]:
    """Create or update a graph entity."""

    def run() -> dict[str, Any]:
        parsed = MemoryEntityCreate.model_validate(request)
        factory = _session_factory()
        with session_scope(factory) as session:
            entity = upsert_memory_entity(session, parsed)
            return {"entity": _dump(MemoryEntityRead.model_validate(entity))}

    return _safe_call(run)


@mcp.tool()
def memory_graph_search_entities(request: dict[str, Any]) -> dict[str, Any]:
    """Search visible graph entities."""

    def run() -> dict[str, Any]:
        parsed = MemoryEntitySearchRequest.model_validate(request)
        factory = _session_factory()
        with session_scope(factory) as session:
            entities = search_memory_entities(session, parsed)
            return {
                "entities": [_dump(MemoryEntityRead.model_validate(entity)) for entity in entities]
            }

    return _safe_call(run)


@mcp.tool()
def memory_graph_add_mention(request: dict[str, Any]) -> dict[str, Any]:
    """Attach a graph entity mention to a readable memory."""

    def run() -> dict[str, Any]:
        parsed = MemoryEntityMentionCreate.model_validate(request)
        factory = _session_factory()
        with session_scope(factory) as session:
            try:
                mention = create_memory_entity_mention(session, parsed)
            except PolicyError as exc:
                record_denial(session, parsed.context, str(exc), memory_id=parsed.memory_id)
                raise
            return {"mention": _dump(MemoryEntityMentionRead.model_validate(mention))}

    return _safe_call(run)


@mcp.tool()
def memory_graph_create_relationship(request: dict[str, Any]) -> dict[str, Any]:
    """Create a graph relationship, optionally backed by a readable source memory."""

    def run() -> dict[str, Any]:
        parsed = MemoryRelationshipCreate.model_validate(request)
        factory = _session_factory()
        with session_scope(factory) as session:
            try:
                relationship = create_memory_relationship(session, parsed)
            except PolicyError as exc:
                record_denial(session, parsed.context, str(exc), memory_id=parsed.source_memory_id)
                raise
            return {
                "relationship": _dump(MemoryRelationshipRead.model_validate(relationship))
            }

    return _safe_call(run)


@mcp.tool()
def memory_graph_search_relationships(request: dict[str, Any]) -> dict[str, Any]:
    """Search visible graph relationships."""

    def run() -> dict[str, Any]:
        parsed = MemoryRelationshipSearchRequest.model_validate(request)
        factory = _session_factory()
        with session_scope(factory) as session:
            relationships = search_memory_relationships(session, parsed)
            return {
                "relationships": [
                    _dump(MemoryRelationshipRead.model_validate(relationship))
                    for relationship in relationships
                ]
            }

    return _safe_call(run)


@mcp.tool()
def belief_assert(request: dict[str, Any]) -> dict[str, Any]:
    """Assert (propose) a belief candidate citing one eligible memory.

    Agent-facing: the agent cites a memory to propose a belief.
    Request shape matches POST /v1/belief-candidates/create.
    """

    def run() -> dict[str, Any]:
        parsed = BeliefCandidateCreateRequest.model_validate(request)
        factory = _session_factory()
        with session_scope(factory) as session:
            try:
                candidate = assert_belief(session, parsed, settings=Settings())
            except PolicyError as exc:
                record_denial(session, parsed.context, str(exc))
                raise
            return {"candidate": _dump(SentimentBeliefCandidateRead.model_validate(candidate))}

    return _safe_call(run)


@mcp.tool()
def belief_list_candidates(request: dict[str, Any]) -> dict[str, Any]:
    """List belief candidates (owner review). Matches POST /v1/belief-candidates/list."""

    def run() -> dict[str, Any]:
        parsed = BeliefCandidateListRequest.model_validate(request)
        factory = _session_factory()
        with session_scope(factory) as session:
            candidates = list_belief_candidates(session, parsed)
            return {
                "candidates": [
                    _dump(SentimentBeliefCandidateRead.model_validate(c))
                    for c in candidates
                ]
            }

    return _safe_call(run)


@mcp.tool()
def belief_approve(candidate_id: str, request: dict[str, Any]) -> dict[str, Any]:
    """Approve a belief candidate, creating/reinforcing the belief.

    Request shape matches POST /v1/belief-candidates/{candidate_id}/approve.
    """

    def run() -> dict[str, Any]:
        parsed = BeliefCandidateDecisionRequest.model_validate(request)
        factory = _session_factory()
        with session_scope(factory) as session:
            try:
                belief = approve_belief_candidate(session, UUID(candidate_id), parsed)
            except PolicyError as exc:
                record_denial(session, parsed.context, str(exc))
                raise
            return _dump(SentimentBeliefRead.model_validate(belief))

    return _safe_call(run)


@mcp.tool()
def belief_reject(candidate_id: str, request: dict[str, Any]) -> dict[str, Any]:
    """Reject a belief candidate. Matches POST /v1/belief-candidates/{candidate_id}/reject."""

    def run() -> dict[str, Any]:
        parsed = BeliefCandidateDecisionRequest.model_validate(request)
        factory = _session_factory()
        with session_scope(factory) as session:
            try:
                candidate = reject_belief_candidate(session, UUID(candidate_id), parsed)
            except PolicyError as exc:
                record_denial(session, parsed.context, str(exc))
                raise
            return _dump(SentimentBeliefCandidateRead.model_validate(candidate))

    return _safe_call(run)


@mcp.tool()
def belief_list(request: dict[str, Any]) -> dict[str, Any]:
    """List beliefs (surfacing/inspection). Honors beliefs_surfacing_enabled.

    Request shape matches POST /v1/beliefs/list.
    """

    def run() -> dict[str, Any]:
        parsed = BeliefListRequest.model_validate(request)
        settings = Settings()
        factory = _session_factory()
        with session_scope(factory) as session:
            beliefs = list_beliefs(
                session, parsed.context,
                settings=settings,
                subject_person_id=parsed.subject_person_id,
                object=parsed.object,
                aspect=parsed.aspect,
                limit=parsed.limit,
                as_of=parsed.as_of,
            )
            return {"beliefs": [_dump(SentimentBeliefRead.model_validate(b)) for b in beliefs]}

    return _safe_call(run)


@mcp.tool()
def memory_candidate_list(request: dict[str, Any]) -> dict[str, Any]:
    """List memory candidates (owner review). Matches POST /v1/memory-candidates/list."""

    def run() -> dict[str, Any]:
        _require_reconciliation_tools()
        parsed = MemoryCandidateListRequest.model_validate(request)
        factory = _session_factory()
        with session_scope(factory) as session:
            candidates = list_memory_candidates(session, parsed)
            return {
                "candidates": [
                    _dump(MemoryCandidateRead.model_validate(c))
                    for c in candidates
                ]
            }

    return _safe_call(run)


@mcp.tool()
def memory_candidate_approve(
    candidate_id: str, request: dict[str, Any]
) -> dict[str, Any]:
    """Approve a memory candidate, creating the memory.

    Request shape matches POST /v1/memory-candidates/{candidate_id}/approve.
    """

    def run() -> dict[str, Any]:
        _require_reconciliation_tools()
        parsed = MemoryCandidateDecisionRequest.model_validate(request)
        factory = _session_factory()
        with session_scope(factory) as session:
            try:
                candidate = approve_memory_candidate(
                    session, UUID(candidate_id), parsed
                )
            except PolicyError as exc:
                record_denial(session, parsed.context, str(exc))
                raise
            return _dump(MemoryCandidateRead.model_validate(candidate))

    return _safe_call(run)


@mcp.tool()
def memory_candidate_reject(
    candidate_id: str, request: dict[str, Any]
) -> dict[str, Any]:
    """Reject a memory candidate. Matches POST /v1/memory-candidates/{candidate_id}/reject."""

    def run() -> dict[str, Any]:
        _require_reconciliation_tools()
        parsed = MemoryCandidateDecisionRequest.model_validate(request)
        factory = _session_factory()
        with session_scope(factory) as session:
            try:
                candidate = reject_memory_candidate(
                    session, UUID(candidate_id), parsed
                )
            except PolicyError as exc:
                record_denial(session, parsed.context, str(exc))
                raise
            return _dump(MemoryCandidateRead.model_validate(candidate))

    return _safe_call(run)


@mcp.tool()
def memory_conflict_list(request: dict[str, Any]) -> dict[str, Any]:
    """List memory conflicts. Matches POST /v1/memory-conflicts/list."""

    def run() -> dict[str, Any]:
        _require_reconciliation_tools()
        parsed = MemoryConflictListRequest.model_validate(request)
        factory = _session_factory()
        with session_scope(factory) as session:
            conflicts = list_memory_conflicts(
                session, parsed.context, parsed.status
            )
            return {
                "conflicts": [
                    _dump(MemoryConflictRead.model_validate(c))
                    for c in conflicts
                ]
            }

    return _safe_call(run)


@mcp.tool()
def memory_conflict_resolve(
    conflict_id: str, request: dict[str, Any]
) -> dict[str, Any]:
    """Resolve or dismiss a memory conflict.
    Matches POST /v1/memory-conflicts/{conflict_id}/resolve.
    """

    def run() -> dict[str, Any]:
        _require_reconciliation_tools()
        parsed = MemoryConflictResolve.model_validate(request)
        factory = _session_factory()
        with session_scope(factory) as session:
            try:
                conflict = resolve_memory_conflict(
                    session, UUID(conflict_id), parsed
                )
            except PolicyError as exc:
                record_denial(session, parsed.context, str(exc))
                raise
            return _dump(MemoryConflictRead.model_validate(conflict))

    return _safe_call(run)


@mcp.tool()
def mental_model_pin(memory_id: str, request: dict[str, Any]) -> dict[str, Any]:
    """Pin an approved reflect-derived memory as a durable mental model.

    Gated by mental_model_pinning_enabled (default OFF). Request shape: {context}.
    """

    def run() -> dict[str, Any]:
        from akasha.mental_models import pin_mental_model

        parsed = MentalModelPinRequest.model_validate(request)
        factory = _session_factory()
        with session_scope(factory) as session:
            try:
                memory = pin_mental_model(
                    session, parsed.context, UUID(memory_id),
                    enabled=Settings().mental_model_pinning_enabled,
                )
            except PolicyError as exc:
                record_denial(session, parsed.context, str(exc))
                raise
            return _dump(MemoryRead.model_validate(memory))

    return _safe_call(run)


@mcp.tool()
def mental_model_unpin(memory_id: str, request: dict[str, Any]) -> dict[str, Any]:
    """Unpin a mental model (metadata retained, pinned=False). Gated + read-gated."""

    def run() -> dict[str, Any]:
        from akasha.mental_models import unpin_mental_model

        parsed = MentalModelPinRequest.model_validate(request)
        factory = _session_factory()
        with session_scope(factory) as session:
            try:
                memory = unpin_mental_model(
                    session, parsed.context, UUID(memory_id),
                    enabled=Settings().mental_model_pinning_enabled,
                )
            except PolicyError as exc:
                record_denial(session, parsed.context, str(exc))
                raise
            return _dump(MemoryRead.model_validate(memory))

    return _safe_call(run)


@mcp.tool()
def mental_model_list(request: dict[str, Any]) -> dict[str, Any]:
    """List the caller's readable pinned mental models. Gated + read-gated."""

    def run() -> dict[str, Any]:
        from akasha.mental_models import list_pinned_mental_models

        parsed = MentalModelListRequest.model_validate(request)
        factory = _session_factory()
        with session_scope(factory) as session:
            memories = list_pinned_mental_models(
                session, parsed.context, limit=parsed.limit,
                enabled=Settings().mental_model_pinning_enabled,
            )
            return {"memories": [_dump(MemoryRead.model_validate(m)) for m in memories]}

    return _safe_call(run)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Akasha MCP server")
    parser.add_argument("--version", action="store_true", help="print version and exit")
    args = parser.parse_args(argv)
    if args.version:
        from akasha import __version__

        print(__version__)
        return
    mcp.run()


if __name__ == "__main__":
    main()