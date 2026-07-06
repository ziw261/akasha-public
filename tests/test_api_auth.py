import pytest
from fastapi.testclient import TestClient

from akasha.api import _constant_time_equal, create_app
from akasha.settings import Settings


def test_healthz_does_not_require_api_key():
    client = TestClient(create_app(Settings(api_key="secret")))

    response = client.get("/healthz")

    assert response.status_code == 200


def test_readyz_does_not_require_api_key_but_checks_database():
    client = TestClient(create_app(Settings(api_key="secret")), raise_server_exceptions=False)

    response = client.get("/readyz")

    assert response.status_code == 503


def test_api_key_required_when_configured():
    client = TestClient(create_app(Settings(api_key="secret")), raise_server_exceptions=False)

    denied = client.get("/v1/families")
    allowed = client.get("/v1/families", headers={"X-Akasha-Key": "secret"})
    bearer_allowed = client.get("/v1/families", headers={"Authorization": "Bearer secret"})

    assert denied.status_code == 401
    assert allowed.status_code != 401
    assert bearer_allowed.status_code != 401


def test_api_keys_accepts_rotation_list():
    client = TestClient(
        create_app(Settings(api_keys="old-secret, new-secret")),
        raise_server_exceptions=False,
    )

    old_allowed = client.get("/v1/families", headers={"X-Akasha-Key": "old-secret"})
    new_allowed = client.get("/v1/families", headers={"Authorization": "Bearer new-secret"})
    denied = client.get("/v1/families", headers={"X-Akasha-Key": "wrong-secret"})

    assert old_allowed.status_code != 401
    assert new_allowed.status_code != 401
    assert denied.status_code == 401


def test_api_key_and_api_keys_are_merged():
    client = TestClient(
        create_app(Settings(api_key="primary-secret", api_keys="secondary-secret")),
        raise_server_exceptions=False,
    )

    primary_allowed = client.get("/v1/families", headers={"X-Akasha-Key": "primary-secret"})
    secondary_allowed = client.get("/v1/families", headers={"X-Akasha-Key": "secondary-secret"})

    assert primary_allowed.status_code != 401
    assert secondary_allowed.status_code != 401


def test_api_key_binding_restricts_context_caller_agent():
    client = TestClient(
        create_app(
            Settings(
                api_keys="hermes-secret,codex-secret",
                api_key_bindings="hermes-secret:hermes,codex-secret:codex",
            )
        ),
        raise_server_exceptions=False,
    )

    context = {
        "caller_agent": "codex",
        "persona": "codex_worker",
        "platform": "cli",
        "surface_context": "private_cli",
        "purpose": "coding",
    }
    denied = client.post(
        "/v1/memories/search",
        headers={"X-Akasha-Key": "hermes-secret"},
        json={"context": context, "query": "anything"},
    )
    allowed_past_auth = client.post(
        "/v1/memories/search",
        headers={"X-Akasha-Key": "codex-secret"},
        json={"context": context, "query": "anything"},
    )

    assert denied.status_code == 403
    assert denied.json()["detail"] == "api key is not authorized for caller_agent"
    assert allowed_past_auth.status_code != 401
    assert allowed_past_auth.status_code != 403


def test_unbound_api_key_allows_legacy_context_behavior():
    client = TestClient(
        create_app(Settings(api_key="shared-secret")),
        raise_server_exceptions=False,
    )

    response = client.post(
        "/v1/memories/search",
        headers={"X-Akasha-Key": "shared-secret"},
        json={
            "context": {
                "caller_agent": "codex",
                "persona": "codex_worker",
                "platform": "cli",
                "surface_context": "private_cli",
                "purpose": "coding",
            },
            "query": "anything",
        },
    )

    assert response.status_code != 401
    assert response.status_code != 403


def test_api_key_binding_rejects_unknown_key_configuration():
    with pytest.raises(ValueError, match="not present"):
        create_app(Settings(api_key="known-secret", api_key_bindings="other-secret:hermes"))


def test_non_ascii_api_key_header_is_rejected_not_errored():
    assert not _constant_time_equal("sécret", "secret")


def test_empty_api_keys_configuration_fails_closed():
    with pytest.raises(ValueError, match="api_keys"):
        create_app(Settings(api_keys=" , "))
