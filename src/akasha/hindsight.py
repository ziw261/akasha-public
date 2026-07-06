"""Hindsight client adapter for Phase 3b — scope→bank mapping + thin HTTP wrapper.

Privacy-critical: the scope→bank mapping guarantees that agent-only/operational
scopes can never produce a bank id (allowlist, never a denylist). Private-to-person
is indexable into a per-owner private bank queried only in private contexts.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple
from urllib import request as urllib_request
from uuid import UUID

from akasha.enums import Visibility

# ---------------------------------------------------------------------------
# Privacy-critical allowlist (Phase 3 — private_to_person IS indexable to a
# per-owner private bank queried only in private contexts; agent_only/operational
# remain excluded)
# ---------------------------------------------------------------------------

INDEXABLE_VISIBILITIES = frozenset(
    {
        Visibility.PRIVATE_TO_PERSON,
        Visibility.VISIBLE_TO_FAMILY,
        Visibility.VISIBLE_IN_CHANNEL,
        Visibility.PROJECT_SCOPED,
    }
)


def is_indexable_visibility(visibility: Visibility) -> bool:
    """True only if *visibility* is in the Phase-3 allowlist (includes private_to_person;
    excludes agent_only and operational)."""
    return visibility in INDEXABLE_VISIBILITIES


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class NonIndexableScopeError(Exception):
    """Raised when a non-indexable visibility is asked for a bank id."""

    def __init__(self, visibility: Visibility) -> None:
        super().__init__(f"non-indexable visibility in scope→bank mapping: {visibility}")


class HindsightError(Exception):
    """Non-2xx response from Hindsight server."""

    def __init__(self, method: str, url: str, status: int, body: dict | None = None) -> None:
        super().__init__(f"Hindsight {method} {url} returned {status}: {body}")


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HindsightConfig:
    """Configuration for Hindsight backend connection.

    Mirror the dataclass pattern from AffectParams in service.py.
    """

    base_url: str = "http://127.0.0.1:8890"
    tenant: str = "default"
    enabled: bool = False
    embedder_id: str = "intfloat/multilingual-e5-small"
    embedder_dims: int = 384
    timeout_s: float = 30.0

    @classmethod
    def from_settings(cls, settings) -> HindsightConfig:
        return cls(
            base_url=getattr(settings, "hindsight_base_url", cls.base_url),
            tenant=getattr(settings, "hindsight_tenant", cls.tenant),
            enabled=getattr(settings, "hindsight_enabled", cls.enabled),
            embedder_id=getattr(settings, "hindsight_embedder_id", cls.embedder_id),
            embedder_dims=getattr(settings, "hindsight_embedder_dims", cls.embedder_dims),
            timeout_s=getattr(settings, "hindsight_timeout_s", cls.timeout_s),
        )


# ---------------------------------------------------------------------------
# Scope tuple (canonical scope fingerprint for bank-id derivation)
# ---------------------------------------------------------------------------


class ScopeTuple(NamedTuple):
    """Canonical scope fields — exact names/types match Memory model's scope columns."""

    visibility: Visibility
    owner_person_id: UUID | None
    family_id: UUID | None
    platform: str | None
    context_id: str | None
    project_ref: str | None


def scope_tuple_from_memory(memory) -> ScopeTuple:
    """Build a ScopeTuple from a Memory row (model or schema instance).

    Coerce visibility to the Visibility enum: the column is a plain String, so a
    freshly-loaded row returns a str (not the enum). Visibility is a StrEnum, so
    Visibility(<value>) round-trips both a str and an enum to the same member — the
    derived bank hash is unchanged, and downstream .value access is safe.
    """
    return ScopeTuple(
        visibility=Visibility(memory.visibility),
        owner_person_id=memory.owner_person_id,
        family_id=memory.family_id,
        platform=memory.platform,
        context_id=memory.context_id,
        project_ref=memory.project_ref,
    )


def canonical_scope_json(scope: ScopeTuple) -> str:
    """Deterministic JSON — sorted keys, UUIDs as str, None preserved as null, enums as .value."""
    d = {
        "visibility": scope.visibility.value,
        "owner_person_id": (
            str(scope.owner_person_id) if scope.owner_person_id is not None else None
        ),
        "family_id": str(scope.family_id) if scope.family_id is not None else None,
        "platform": scope.platform,
        "context_id": scope.context_id,
        "project_ref": scope.project_ref,
    }
    return json.dumps(d, sort_keys=True, separators=(",", ":"))


def scope_bank_id(scope: ScopeTuple) -> str:
    """Opaque bank id derived from canonical scope JSON.

    Raises NonIndexableScopeError if visibility is not in the Phase-3 allowlist
    (agent_only, operational). Private-to-person succeeds and produces a per-owner
    opaque bank id.
    The id contains NO raw scope values — only a truncated SHA-256 hash.
    """
    if not is_indexable_visibility(scope.visibility):
        raise NonIndexableScopeError(scope.visibility)

    json_str = canonical_scope_json(scope)
    h = hashlib.sha256(json_str.encode()).hexdigest()[:16]
    return f"akasha_v1_e5small_{h}"


def memory_doc_id(memory_id) -> str:
    """Document id within a Hindsight bank."""
    return f"akasha_memory:{memory_id}"


# ---------------------------------------------------------------------------
# Transport
# ---------------------------------------------------------------------------

def _default_transport(method: str, url: str, json_body: dict | None = None) -> tuple[int, dict]:
    """Default HTTP transport using stdlib urllib.request."""
    data = json.dumps(json_body).encode() if json_body is not None else None
    req = urllib_request.Request(url, data=data, method=method)
    if json_body is not None:
        req.add_header("Content-Type", "application/json")

    try:
        resp = urllib_request.urlopen(req)
    except urllib_request.HTTPError as exc:
        # A 4xx/5xx response must RAISE (like a non-2xx from a successful urlopen below) —
        # returning the code silently let callers (sync/invalidate) mark work "synced" when
        # Hindsight actually failed, so the doc was never indexed/deleted.
        err_body: dict = {}
        try:
            raw = exc.read()
            if raw:
                err_body = json.loads(raw)
        except (json.JSONDecodeError, OSError, ValueError):
            err_body = {}
        raise HindsightError(method, url, exc.code, err_body) from exc  # type: ignore[attr-defined]
    except Exception as exc:
        raise HindsightError(method, url, 0, {"error": str(exc)}) from exc

    status = resp.status
    body: dict = {}
    try:
        decoded = resp.read()
        if decoded:
            body = json.loads(decoded)
    except (json.JSONDecodeError, OSError):
        body = {}

    if status < 200 or status >= 300:
        raise HindsightError(method, url, status, body)

    return (status, body)


# ---------------------------------------------------------------------------
# HindsightClient
# ---------------------------------------------------------------------------

class HindsightClient:
    """Thin HTTP wrapper for Hindsight API. No real network in unit tests."""

    def __init__(
        self,
        config: HindsightConfig,
        transport: Callable | None = None,
    ) -> None:
        self._config = config
        self._transport = transport or _default_transport

    # -- URL helpers --------------------------------------------------------

    def _bank_url(self, bank_id: str) -> str:
        return f"{self._config.base_url}/v1/{self._config.tenant}/banks/{bank_id}"

    def _documents_url(self, bank_id: str) -> str:
        return f"{self._config.base_url}/v1/{self._config.tenant}/banks/{bank_id}/documents"

    def _documents_item_url(self, bank_id: str, doc_id: str) -> str:
        return (
            f"{self._config.base_url}/v1/{self._config.tenant}"
            f"/banks/{bank_id}/documents/{doc_id}"
        )

    def _recall_url(self, bank_id: str) -> str:
        return f"{self._config.base_url}/v1/{self._config.tenant}/banks/{bank_id}/memories/recall"

    # -- Request helpers ----------------------------------------------------

    def _call(self, method: str, url: str, body: dict | None = None) -> tuple[int, dict]:
        return self._transport(method, url, body)

    # -- Public API ---------------------------------------------------------

    def ensure_bank(self, bank_id: str) -> None:
        """Create or ensure a Hindsight bank exists.

        Hindsight 0.8.3 `PUT /v1/{tenant}/banks/{id}` requires a JSON body
        (CreateBankRequest); all of its fields are optional, so an empty object
        creates/ensures the bank with default disposition. Idempotent.
        """
        self._call("PUT", self._bank_url(bank_id), {})

    def _memories_url(self, bank_id: str) -> str:
        return f"{self._config.base_url}/v1/{self._config.tenant}/banks/{bank_id}/memories"

    def upsert_document(
        self, bank_id: str, doc_id: str, content: str, metadata: dict | None = None
    ) -> None:
        """Upsert one memory into a Hindsight bank.

        Hindsight 0.8.3 ingests via `POST /banks/{id}/memories` with a RetainRequest
        (``items: [MemoryItem]``). A MemoryItem requires ``content``; ``document_id``
        ties it to the Akasha memory for idempotent replace, ``update_mode=replace``
        makes re-sync overwrite, and ``async=false`` processes synchronously so recall
        reflects the write immediately. Metadata values must be strings.
        """
        item: dict[str, object] = {
            "content": content,
            "document_id": doc_id,
            "update_mode": "replace",
        }
        if metadata:
            item["metadata"] = {str(k): str(v) for k, v in metadata.items()}
        self._call("POST", self._memories_url(bank_id), {"items": [item], "async": False})

    def delete_document(self, bank_id: str, doc_id: str) -> None:
        """Delete a document from a Hindsight bank."""
        self._call("DELETE", self._documents_item_url(bank_id, doc_id))

    def recall(
        self, bank_id: str, query: str, k: int = 5, tags: list[str] | None = None
    ) -> dict:
        """Recall ranked memories from a Hindsight bank.

        NOTE: Hindsight 0.8.3 `max_tokens` is a TOKEN budget on the returned context,
        NOT a result count — capping it to ``k`` (a small per-bank count) starves recall
        to a few tokens. We derive a healthy token budget from ``k`` (with a floor); the
        service applies the real result cap downstream (eligibility intersect + memory_limit
        after RRF), so returning a fuller ranked candidate set here is correct.
        """
        body: dict[str, object] = {"query": query, "max_tokens": max(1024, int(k) * 400)}
        if tags is not None:
            body["tags"] = tags
        _, result = self._call("POST", self._recall_url(bank_id), body)
        return result
