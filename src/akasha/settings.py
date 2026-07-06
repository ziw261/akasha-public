from pathlib import Path
from typing import Any

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="AKASHA_", env_file=".env", extra="ignore")

    database_url: str = "postgresql+psycopg://akasha:akasha@localhost:5432/akasha"
    host: str = "127.0.0.1"
    port: int = 8765
    log_level: str = "info"
    echo_sql: bool = False
    request_timeout_ms: int = Field(default=200, ge=1)
    api_key: str | None = None
    api_keys: str | None = None
    api_key_bindings: str | None = None
    strict_context_validation: bool = False
    beliefs_surfacing_enabled: bool = False
    belief_approval_policy: str = "auto"
    embedding_provider: str | None = None
    embedding_model_id: str | None = None
    embedding_endpoint: str | None = None
    embedding_api_key: str | None = None
    embedding_dimensions: int = Field(default=64, ge=1, le=4096)
    embedding_timeout_seconds: float = Field(default=30.0, ge=1.0, le=300.0)
    reconciliation_review_tools_enabled: bool = False
    reconciliation_detect_enabled: bool = False
    # Belief extraction (Phase 4 (A)-3 v1f-PLUMBING, DISABLED-BY-DEFAULT)
    belief_extraction_enabled: bool = False
    belief_extractor_endpoint: str | None = None
    belief_extractor_model: str | None = None
    belief_extractor_api_key: str | None = None
    belief_extractor_timeout_seconds: float = Field(default=30.0, ge=1.0, le=300.0)
    # A2: deterministic affect-aggregation extraction (Phase 4 (A) item #2 — default-OFF)
    belief_affect_extraction_enabled: bool = False
    belief_catchup_enabled: bool = False
    belief_affect_valence_threshold: float = Field(default=0.15, ge=0.0, le=1.0)
    # Belief projection params (BeliefParams.from_settings reads these; used by the
    # catch-up detection + recompute so selection and result stay consistent).
    belief_min_weight: float = Field(default=1.0, ge=0.0)
    belief_stale_after_days: float = Field(default=180.0, gt=0.0)
    # Extraction envelope (Phase 4 (A) item #1 — default-OFF shadow mode)
    extraction_envelope_enabled: bool = False
    # Reflect (Phase 4 (A) item #4 — default-OFF, operator-gated)
    reflect_enabled: bool = False
    reflect_auto_refresh_enabled: bool = False
    mental_model_pinning_enabled: bool = False
    # Hindsight (derived vector index) — default-OFF; fields mirror HindsightConfig
    # defaults so HindsightConfig.from_settings can read them from AKASHA_HINDSIGHT_*.
    hindsight_enabled: bool = False
    hindsight_base_url: str = "http://127.0.0.1:8890"
    hindsight_tenant: str = "default"
    hindsight_embedder_id: str = "intfloat/multilingual-e5-small"
    hindsight_embedder_dims: int = 384
    hindsight_timeout_s: float = Field(default=30.0, gt=0.0)
    # Affect re-weighting (Phase 1, tuning-deferred per docs/phase-1.md). Only these
    # constants are tunable; the formula shape and axis names are frozen (C0.4).
    affect_salience_halflife_seconds: float = Field(default=604800.0, gt=0.0)
    affect_salience_emotion_factor: float = Field(default=2.0, ge=0.0)
    affect_reweight_cap: float = Field(default=0.25, ge=0.0, le=1.0)
    affect_salience_weight: float = Field(default=0.5, ge=0.0)
    affect_mood_weight: float = Field(default=0.5, ge=0.0)
    affect_mood_halflife_seconds: float = Field(default=86400.0, gt=0.0)


def load_settings(config_path: Path | None = None) -> Settings:
    if not config_path:
        return Settings()

    data: dict[str, Any] = {}
    if config_path.exists():
        loaded = yaml.safe_load(config_path.read_text()) or {}
        if not isinstance(loaded, dict):
            msg = f"Config must be a mapping: {config_path}"
            raise ValueError(msg)
        data.update(loaded)
    return Settings(**data)
