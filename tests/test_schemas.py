from uuid import uuid4

from pydantic import ValidationError

from akasha.enums import MemoryType, Platform, SurfaceContext, Visibility
from akasha.schemas import (
    ContextEnvelope,
    ConversationContextCreate,
    MemoryCreate,
    PersonIdentityCreate,
    SearchRequest,
)


def test_memory_create_bounds_sensitivity():
    try:
        MemoryCreate(
            owner_person_id=uuid4(),
            memory_type=MemoryType.SEMANTIC_FACT,
            content="fact",
            visibility=Visibility.PRIVATE_TO_PERSON,
            sensitivity=99,
        )
    except ValidationError as exc:
        assert "sensitivity" in str(exc)
    else:
        raise AssertionError("expected sensitivity validation failure")


def test_identity_and_context_schema_accept_expected_values():
    person_id = uuid4()

    identity = PersonIdentityCreate(
        person_id=person_id,
        platform=Platform.DISCORD,
        platform_user_id="discord-user-1",
    )
    context = ConversationContextCreate(
        platform=Platform.DISCORD,
        context_id="channel-1",
        context_type=SurfaceContext.FAMILY_CHANNEL,
    )

    assert identity.person_id == person_id
    assert context.context_type == SurfaceContext.FAMILY_CHANNEL


def test_search_embedding_query_requires_model_and_vector_together():
    context = ContextEnvelope(
        caller_agent="hermes",
        persona="nanami",
        platform="discord",
        surface_context="family_channel",
        purpose="chat",
    )

    try:
        SearchRequest(context=context, embedding_model_id="test-model")
    except ValidationError as exc:
        assert "embedding_model_id and query_embedding" in str(exc)
    else:
        raise AssertionError("expected vector search validation failure")
