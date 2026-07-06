"""Audit fix: the default Hindsight transport must RAISE on HTTP 4xx/5xx.

Regression guard — previously an HTTPError was swallowed (returned as (code, {})),
so a failed sync/delete still marked the row "synced" and completed the job. The
existing hindsight tests inject fake transports, so they never exercised the real
_default_transport path.
"""

import urllib.error

import pytest

from akasha.hindsight import HindsightClient, HindsightConfig, HindsightError


def _raise_500(req, *args, **kwargs):
    raise urllib.error.HTTPError(
        getattr(req, "full_url", "http://test/hindsight"),
        500,
        "server error",
        None,
        None,
    )


def test_default_transport_raises_on_http_error(monkeypatch):
    """A 5xx from the real urllib transport surfaces as HindsightError (not swallowed)."""
    monkeypatch.setattr("akasha.hindsight.urllib_request.urlopen", _raise_500)
    client = HindsightClient(HindsightConfig(enabled=True))

    with pytest.raises(HindsightError) as excinfo:
        client.ensure_bank("bank_a")
    assert "500" in str(excinfo.value)

    with pytest.raises(HindsightError):
        client.upsert_document("bank_a", "doc_1", "content")

    with pytest.raises(HindsightError):
        client.delete_document("bank_a", "doc_1")
