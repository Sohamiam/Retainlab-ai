"""Centralized Pydantic-settings configuration. Loaded once at startup."""
from __future__ import annotations

from functools import lru_cache
from typing import Annotated, List

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- Postgres ---
    database_url: str = Field(
        default="postgresql+asyncpg://retainlab:retainlab@localhost:5432/retainlab"
    )
    database_url_sync: str = Field(
        default="postgresql://retainlab:retainlab@localhost:5432/retainlab"
    )

    # --- Mongo ---
    mongo_url: str = Field(
        default="mongodb://retainlab:retainlab@localhost:27017/retainlab?authSource=admin"
    )
    mongo_db: str = Field(default="retainlab")

    # --- LLM ---
    llm_provider: str = Field(default="mock")
    openai_api_key: str | None = None
    anthropic_api_key: str | None = None
    gemini_api_key: str | None = None
    llm_model: str = Field(default="gpt-4o-mini")
    llm_temperature: float = Field(default=0.1)
    llm_max_tokens: int = Field(default=2048)

    # --- Embeddings ---
    embedding_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2"
    )
    embedding_dim: int = Field(default=384)

    # --- ML ---
    seed: int = Field(default=42)
    train_frac: float = Field(default=0.70)
    val_frac: float = Field(default=0.15)
    test_frac: float = Field(default=0.15)

    # --- API ---
    api_host: str = Field(default="0.0.0.0")
    api_port: int = Field(default=8000)
    cors_origins: Annotated[List[str], NoDecode] = Field(
        default=["http://localhost:3000", "http://127.0.0.1:3000"]
    )
    log_level: str = Field(default="INFO")

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _split_origins(cls, v):
        if isinstance(v, str):
            return [s.strip() for s in v.split(",") if s.strip()]
        return v

    @field_validator("train_frac", "val_frac", "test_frac")
    @classmethod
    def _unit_interval(cls, v: float) -> float:
        if not 0.0 < v < 1.0:
            raise ValueError("fractions must be in (0, 1)")
        return v


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
