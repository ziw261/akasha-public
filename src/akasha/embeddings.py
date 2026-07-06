import hashlib
import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Protocol

from akasha.settings import Settings


class EmbeddingGenerator(Protocol):
    model_id: str

    def embed(self, text: str) -> list[float]:
        ...


@dataclass(frozen=True)
class HashEmbeddingGenerator:
    model_id: str = "akasha-hash-v1"
    dimensions: int = 64

    def embed(self, text: str) -> list[float]:
        values = []
        counter = 0
        while len(values) < self.dimensions:
            digest = hashlib.sha256(f"{counter}:{text}".encode()).digest()
            for byte in digest:
                values.append((byte / 127.5) - 1.0)
                if len(values) >= self.dimensions:
                    break
            counter += 1
        return values


@dataclass(frozen=True)
class OpenAICompatibleEmbeddingGenerator:
    endpoint: str
    api_key: str
    model_id: str
    timeout_seconds: float = 30.0

    def embed(self, text: str) -> list[float]:
        body = json.dumps({"model": self.model_id, "input": text}).encode("utf-8")
        request = urllib.request.Request(
            self.endpoint,
            data=body,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            msg = f"embedding provider request failed: {exc}"
            raise RuntimeError(msg) from exc

        try:
            embedding = payload["data"][0]["embedding"]
            if not isinstance(embedding, list) or not embedding:
                msg = "embedding provider returned an empty embedding"
                raise RuntimeError(msg)
            return [float(value) for value in embedding]
        except RuntimeError:
            raise
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            msg = "embedding provider response did not include data[0].embedding"
            raise RuntimeError(msg) from exc


def build_embedding_generator(settings: Settings) -> EmbeddingGenerator | None:
    provider = (settings.embedding_provider or "").strip().lower()
    if not provider:
        return None
    if provider == "hash":
        return HashEmbeddingGenerator(
            model_id=settings.embedding_model_id or "akasha-hash-v1",
            dimensions=settings.embedding_dimensions,
        )
    if provider == "openai_compatible":
        if not settings.embedding_endpoint:
            raise ValueError("embedding_endpoint is required for openai_compatible provider")
        if not settings.embedding_api_key:
            raise ValueError("embedding_api_key is required for openai_compatible provider")
        if not settings.embedding_model_id:
            raise ValueError("embedding_model_id is required for openai_compatible provider")
        return OpenAICompatibleEmbeddingGenerator(
            endpoint=settings.embedding_endpoint,
            api_key=settings.embedding_api_key,
            model_id=settings.embedding_model_id,
            timeout_seconds=settings.embedding_timeout_seconds,
        )
    raise ValueError(f"unknown embedding_provider: {settings.embedding_provider}")
