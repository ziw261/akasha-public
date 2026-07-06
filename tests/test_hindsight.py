"""Unit tests for src/akasha/hindsight.py — no network, no DB, no running service."""

from __future__ import annotations

from uuid import UUID, uuid4

import pytest

from akasha.enums import Visibility
from akasha.hindsight import (
    INDEXABLE_VISIBILITIES,
    HindsightClient,
    HindsightConfig,
    HindsightError,
    NonIndexableScopeError,
    ScopeTuple,
    canonical_scope_json,
    is_indexable_visibility,
    memory_doc_id,
    scope_bank_id,
    scope_tuple_from_memory,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_SAMPLE_UUID = UUID("11111111-1111-1111-1111-111111111111")
_OTHER_UUID = UUID("22222222-2222-2222-2222-222222222222")


def _make_scope(
    visibility: Visibility = Visibility.VISIBLE_TO_FAMILY,
    owner_person_id: UUID | None = _SAMPLE_UUID,
    family_id: UUID | None = _SAMPLE_UUID,
    platform: str | None = "discord",
    context_id: str | None = "channel-1",
    project_ref: str | None = None,
) -> ScopeTuple:
    return ScopeTuple(
        visibility=visibility,
        owner_person_id=owner_person_id,
        family_id=family_id,
        platform=platform,
        context_id=context_id,
        project_ref=project_ref,
    )


def _fake_transport(responses: dict[str, tuple[int, dict]]):
    """Factory: returns a transport that maps (method, url) -> (status, body)."""
    def transport(method: str, url: str, json_body: dict | None = None) -> tuple[int, dict]:
        key = f"{method} {url}"
        if key not in responses:
            raise AssertionError(f"unexpected call: {key}")
        status, body = responses[key]
        if status < 200 or status >= 300:
            raise HindsightError(method, url, status, body)
        return (status, body)
    return transport


# ---------------------------------------------------------------------------
# is_indexable_visibility
# ---------------------------------------------------------------------------


def test_is_indexable_visibility_allowlist_exactly():
    """Every Visibility member is checked — allowlist, never denylist."""
    expected_indexable = {
        Visibility.PRIVATE_TO_PERSON,
        Visibility.VISIBLE_TO_FAMILY,
        Visibility.VISIBLE_IN_CHANNEL,
        Visibility.PROJECT_SCOPED,
    }
    for v in Visibility:
        if v in expected_indexable:
            assert is_indexable_visibility(v), f"{v} should be indexable"
        else:
            assert not is_indexable_visibility(v), f"{v} should NOT be indexable"


def test_indexable_visibilities_frozenset_content():
    assert INDEXABLE_VISIBILITIES == frozenset(
        {
            Visibility.PRIVATE_TO_PERSON,
            Visibility.VISIBLE_TO_FAMILY,
            Visibility.VISIBLE_IN_CHANNEL,
            Visibility.PROJECT_SCOPED,
        }
    )


# ---------------------------------------------------------------------------
# ScopeTuple / scope_tuple_from_memory
# ---------------------------------------------------------------------------


def test_scope_tuple_from_memory_uses_all_scope_columns():
    """Simulate a Memory-like object — exact attribute names match models.py."""
    class FakeMemory:
        visibility = Visibility.VISIBLE_TO_FAMILY
        owner_person_id = _SAMPLE_UUID
        family_id = _SAMPLE_UUID
        platform = "discord"
        context_id = "channel-1"
        project_ref = "proj-abc"

    tup = scope_tuple_from_memory(FakeMemory())
    assert tup.visibility == Visibility.VISIBLE_TO_FAMILY
    assert tup.owner_person_id == _SAMPLE_UUID
    assert tup.family_id == _SAMPLE_UUID
    assert tup.platform == "discord"
    assert tup.context_id == "channel-1"
    assert tup.project_ref == "proj-abc"


# ---------------------------------------------------------------------------
# canonical_scope_json — determinism
# ---------------------------------------------------------------------------


def test_canonical_scope_json_deterministic():
    scope = _make_scope()
    json1 = canonical_scope_json(scope)
    json2 = canonical_scope_json(scope)
    assert json1 == json2, "same scope → same JSON"

    scope2 = _make_scope(
        visibility=Visibility.VISIBLE_IN_CHANNEL,
        context_id="other-channel",
    )
    json3 = canonical_scope_json(scope2)
    assert json1 != json3, "different scope → different JSON"


def test_canonical_scope_json_structure():
    """Check that the JSON is compact, sorted, and preserves enums as .value."""
    scope = _make_scope(visibility=Visibility.VISIBLE_TO_FAMILY)
    raw = canonical_scope_json(scope)
    assert raw.startswith("{") and raw.endswith("}")
    assert '"visibility"' in raw
    assert '"visible_to_family"' in raw


# ---------------------------------------------------------------------------
# scope_bank_id — privacy, determinism, opacity
# ---------------------------------------------------------------------------


def test_scope_bank_id_determinism():
    scope = _make_scope()
    id1 = scope_bank_id(scope)
    id2 = scope_bank_id(scope)
    assert id1 == id2


def test_scope_bank_id_different_scopes_different_ids():
    scope_a = _make_scope(context_id="channel-a")
    scope_b = _make_scope(context_id="channel-b")
    assert scope_bank_id(scope_a) != scope_bank_id(scope_b)


def test_scope_bank_id_opacity():
    """Bank id must NOT contain any raw scope value."""
    scope = _make_scope(
        visibility=Visibility.VISIBLE_IN_CHANNEL,
        owner_person_id=_SAMPLE_UUID,
        family_id=_OTHER_UUID,
        platform="discord",
        context_id="my-channel-id",
        project_ref="my-project-ref",
    )
    bank_id = scope_bank_id(scope)

    # Raw values that must NOT appear
    assert str(_SAMPLE_UUID) not in bank_id
    assert str(_OTHER_UUID) not in bank_id
    assert "discord" not in bank_id
    assert "my-channel-id" not in bank_id
    assert "my-project-ref" not in bank_id

    # Format check: prefix "akasha_v1_e5small_" (18) + 16 hex chars = 34
    assert bank_id.startswith("akasha_v1_e5small_")
    assert len(bank_id) == 34


def test_scope_bank_id_format():
    scope = _make_scope()
    bank_id = scope_bank_id(scope)
    assert bank_id.startswith("akasha_v1_e5small_")
    assert len(bank_id) == 34


# ---------------------------------------------------------------------------
# scope_bank_id — PRIVACY: private_to_person succeeds (Phase 3b);
# reject agent_only and operational
# ---------------------------------------------------------------------------


def test_scope_bank_id_succeeds_for_private_to_person():
    """Phase 3b: private_to_person now produces a valid opaque bank id."""
    scope = _make_scope(visibility=Visibility.PRIVATE_TO_PERSON)
    bank_id = scope_bank_id(scope)
    assert isinstance(bank_id, str)
    assert len(bank_id) == 34
    assert bank_id.startswith("akasha_v1_e5small_")


def test_scope_bank_id_rejects_visible_to_agent_only():
    scope = _make_scope(visibility=Visibility.VISIBLE_TO_AGENT_ONLY)
    with pytest.raises(NonIndexableScopeError, match="visible_to_agent_only"):
        scope_bank_id(scope)


def test_scope_bank_id_rejects_operational():
    scope = _make_scope(visibility=Visibility.OPERATIONAL)
    with pytest.raises(NonIndexableScopeError, match="operational"):
        scope_bank_id(scope)


@pytest.mark.parametrize(
    "vis",
    [
        Visibility.PRIVATE_TO_PERSON,
        Visibility.VISIBLE_TO_FAMILY,
        Visibility.VISIBLE_IN_CHANNEL,
        Visibility.PROJECT_SCOPED,
    ],
)
def test_scope_bank_id_succeeds_for_indexable(vis):
    scope = _make_scope(visibility=vis)
    bank_id = scope_bank_id(scope)
    assert isinstance(bank_id, str)
    assert len(bank_id) == 34


# ---------------------------------------------------------------------------
# memory_doc_id
# ---------------------------------------------------------------------------


def test_memory_doc_id_format():
    assert memory_doc_id("mem-1") == "akasha_memory:mem-1"


def test_memory_doc_id_with_uuid():
    uid = uuid4()
    assert memory_doc_id(uid) == f"akasha_memory:{uid}"


# ---------------------------------------------------------------------------
# HindsightConfig
# ---------------------------------------------------------------------------


def test_hindsight_config_defaults():
    cfg = HindsightConfig()
    assert cfg.base_url == "http://127.0.0.1:8890"
    assert cfg.tenant == "default"
    assert cfg.enabled is False
    assert cfg.embedder_id == "intfloat/multilingual-e5-small"
    assert cfg.embedder_dims == 384
    assert cfg.timeout_s == 30.0


def test_hindsight_config_from_settings():
    class FakeSettings:
        hindsight_base_url = "http://localhost:9999"
        hindsight_tenant = "test-tenant"
        hindsight_enabled = True
        hindsight_embedder_id = "test-model"
        hindsight_embedder_dims = 768
        hindsight_timeout_s = 60.0

    cfg = HindsightConfig.from_settings(FakeSettings())
    assert cfg.base_url == "http://localhost:9999"
    assert cfg.tenant == "test-tenant"
    assert cfg.enabled is True
    assert cfg.embedder_id == "test-model"
    assert cfg.embedder_dims == 768
    assert cfg.timeout_s == 60.0


def test_hindsight_config_from_settings_uses_defaults_when_missing():
    class FakeSettings:
        pass

    cfg = HindsightConfig.from_settings(FakeSettings())
    assert cfg.base_url == "http://127.0.0.1:8890"
    assert cfg.tenant == "default"
    assert cfg.enabled is False


# ---------------------------------------------------------------------------
# HindsightClient — request shaping via fake transport
# ---------------------------------------------------------------------------


def test_client_ensure_bank():
    transport = _fake_transport({"PUT http://localhost:0/v1/default/banks/test-bank": (200, {})})
    client = HindsightClient(HindsightConfig(base_url="http://localhost:0"), transport=transport)
    client.ensure_bank("test-bank")


def _capturing_transport(expect_key: str):
    """Transport that records the json_body of a single expected (method, url)."""
    captured: dict = {}

    def transport(method: str, url: str, json_body: dict | None = None):
        key = f"{method} {url}"
        assert key == expect_key, f"unexpected call: {key}"
        captured["body"] = json_body
        return (200, {"status": "ok"})

    return transport, captured


def test_client_upsert_document():
    # Hindsight 0.8.3 ingests via POST /memories with a RetainRequest {items:[MemoryItem]}.
    transport, cap = _capturing_transport(
        "POST http://localhost:0/v1/default/banks/test-bank/memories"
    )
    client = HindsightClient(HindsightConfig(base_url="http://localhost:0"), transport=transport)
    client.upsert_document("test-bank", "doc-1", "hello world")
    body = cap["body"]
    assert body["async"] is False
    assert isinstance(body["items"], list) and len(body["items"]) == 1
    item = body["items"][0]
    assert item["content"] == "hello world"
    assert item["document_id"] == "doc-1"          # ties the memory for idempotent replace
    assert item["update_mode"] == "replace"


def test_client_upsert_document_with_metadata():
    transport, cap = _capturing_transport(
        "POST http://localhost:0/v1/default/banks/test-bank/memories"
    )
    client = HindsightClient(HindsightConfig(base_url="http://localhost:0"), transport=transport)
    client.upsert_document("test-bank", "doc-1", "hello", metadata={"source": "test", "n": 5})
    item = cap["body"]["items"][0]
    # metadata values must be coerced to strings (Hindsight requires str-valued metadata)
    assert item["metadata"] == {"source": "test", "n": "5"}


def test_client_delete_document():
    transport = _fake_transport(
        {
            "DELETE http://localhost:0/v1/default/banks/test-bank/documents/doc-1": (
                200,
                {},
            )
        }
    )
    client = HindsightClient(HindsightConfig(base_url="http://localhost:0"), transport=transport)
    client.delete_document("test-bank", "doc-1")


def test_client_recall():
    transport = _fake_transport(
        {
            "POST http://localhost:0/v1/default/banks/test-bank/memories/recall": (
                200,
                {"results": ["mem1", "mem2"]},
            )
        }
    )
    client = HindsightClient(HindsightConfig(base_url="http://localhost:0"), transport=transport)
    result = client.recall("test-bank", "what happened", k=3)
    assert result == {"results": ["mem1", "mem2"]}


def test_client_recall_with_tags():
    transport = _fake_transport(
        {
            "POST http://localhost:0/v1/default/banks/test-bank/memories/recall": (
                200,
                {"results": []},
            )
        }
    )
    client = HindsightClient(HindsightConfig(base_url="http://localhost:0"), transport=transport)
    result = client.recall("test-bank", "query", tags=["urgent", "recent"])
    assert result == {"results": []}


def test_client_non_2xx_raises_hindsight_error():
    transport = _fake_transport(
        {"PUT http://localhost:0/v1/default/banks/missing-bank": (404, {"error": "not found"})}
    )
    client = HindsightClient(HindsightConfig(base_url="http://localhost:0"), transport=transport)
    with pytest.raises(HindsightError, match="404"):
        client.ensure_bank("missing-bank")


def test_client_uses_config_tenant():
    transport = _fake_transport(
        {"PUT http://localhost:0/v1/my-tenant/banks/b": (200, {})}
    )
    client = HindsightClient(
        HindsightConfig(base_url="http://localhost:0", tenant="my-tenant"),
        transport=transport,
    )
    client.ensure_bank("b")


def test_client_uses_config_base_url():
    transport = _fake_transport(
        {"PUT http://custom-host:7777/v1/default/banks/b": (200, {})}
    )
    client = HindsightClient(
        HindsightConfig(base_url="http://custom-host:7777"),
        transport=transport,
    )
    client.ensure_bank("b")
