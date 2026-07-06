import urllib.error
import urllib.request

import pytest

from akasha.embeddings import (
    HashEmbeddingGenerator,
    OpenAICompatibleEmbeddingGenerator,
    build_embedding_generator,
)
from akasha.settings import Settings


class _FakeResponse:
    def __init__(self, body: bytes):
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def read(self):
        return self.body


def test_hash_embedding_generator_is_deterministic_and_bounded():
    generator = HashEmbeddingGenerator(dimensions=8)

    first = generator.embed("Akasha memory")
    second = generator.embed("Akasha memory")

    assert first == second
    assert len(first) == 8
    assert all(-1.0 <= value <= 1.0 for value in first)


def test_build_embedding_generator_returns_none_without_provider():
    assert build_embedding_generator(Settings()) is None


def test_build_embedding_generator_supports_hash_provider():
    generator = build_embedding_generator(
        Settings(
            embedding_provider="hash",
            embedding_model_id="local-test",
            embedding_dimensions=4,
        )
    )

    assert generator is not None
    assert generator.model_id == "local-test"
    assert len(generator.embed("test")) == 4


def test_openai_compatible_provider_requires_endpoint_key_and_model():
    with pytest.raises(ValueError, match="embedding_endpoint"):
        build_embedding_generator(Settings(embedding_provider="openai_compatible"))

    with pytest.raises(ValueError, match="embedding_api_key"):
        build_embedding_generator(
            Settings(
                embedding_provider="openai_compatible",
                embedding_endpoint="https://example.invalid/v1/embeddings",
            )
        )

    with pytest.raises(ValueError, match="embedding_model_id"):
        build_embedding_generator(
            Settings(
                embedding_provider="openai_compatible",
                embedding_endpoint="https://example.invalid/v1/embeddings",
                embedding_api_key="secret",
            )
        )


def test_build_embedding_generator_rejects_unknown_provider():
    with pytest.raises(ValueError, match="unknown embedding_provider"):
        build_embedding_generator(Settings(embedding_provider="unknown"))


def test_openai_compatible_embedding_generator_posts_expected_request(monkeypatch):
    seen = {}

    def fake_urlopen(request, timeout):
        seen["timeout"] = timeout
        seen["url"] = request.full_url
        seen["headers"] = dict(request.header_items())
        seen["body"] = request.data.decode()
        return _FakeResponse(b'{"data":[{"embedding":[0.1, 0.2, 0.3]}]}')

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    generator = OpenAICompatibleEmbeddingGenerator(
        endpoint="https://example.invalid/v1/embeddings",
        api_key="secret",
        model_id="test-model",
        timeout_seconds=12.0,
    )

    embedding = generator.embed("hello")

    assert embedding == [0.1, 0.2, 0.3]
    assert seen["timeout"] == 12.0
    assert seen["url"] == "https://example.invalid/v1/embeddings"
    assert seen["headers"]["Authorization"] == "Bearer secret"
    assert '"model": "test-model"' in seen["body"]
    assert '"input": "hello"' in seen["body"]


def test_openai_compatible_embedding_generator_rejects_bad_responses(monkeypatch):
    def empty_urlopen(_request, timeout):
        return _FakeResponse(b'{"data":[{"embedding":[]}]}')

    monkeypatch.setattr(urllib.request, "urlopen", empty_urlopen)
    generator = OpenAICompatibleEmbeddingGenerator(
        endpoint="https://example.invalid/v1/embeddings",
        api_key="secret",
        model_id="test-model",
    )

    with pytest.raises(RuntimeError, match="empty embedding"):
        generator.embed("hello")


def test_openai_compatible_embedding_generator_wraps_network_errors(monkeypatch):
    def failing_urlopen(_request, timeout):
        raise urllib.error.URLError("offline")

    monkeypatch.setattr(urllib.request, "urlopen", failing_urlopen)
    generator = OpenAICompatibleEmbeddingGenerator(
        endpoint="https://example.invalid/v1/embeddings",
        api_key="secret",
        model_id="test-model",
    )

    with pytest.raises(RuntimeError, match="provider request failed"):
        generator.embed("hello")
