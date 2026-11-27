from functools import lru_cache
from typing import List
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(".env", "../.env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "LLM Routing & Memory POC"
    app_version: str = "1.0.0"
    api_v1_prefix: str = "/api/v1"
    app_secret: str = Field(default="dev-secret-change-in-production")
    allowed_origins: str = Field(default="http://localhost:3000")

    # Vercel AI Gateway — single shared API key for all three agents
    ai_gateway_api_key: str = Field(default="")
    ai_gateway_base_url: str = Field(default="https://ai-gateway.vercel.sh/v1")

    # Per-agent configurable model IDs (all routed through Vercel AI Gateway)
    # These can be changed without modifying any agent or routing logic.
    lightweight_model_id: str = Field(default="recursive/flint-v1.0")
    deep_listening_model_id: str = Field(default="nvidia/nemotron-3.5-lightning-free")
    guided_reflection_model_id: str = Field(default="meta/llama-3.1-8b")

    # Fallback model IDs (also via Vercel AI Gateway)
    lightweight_fallback_model_id: str = Field(default="meta/llama-3.1-8b")
    deep_listening_fallback_model_id: str = Field(default="recursive/flint-v1.0")
    guided_reflection_fallback_model_id: str = Field(default="nvidia/nemotron-3.5-lightning-free")

    # Provider resilience
    provider_timeout_seconds: float = Field(default=45.0)
    provider_max_retries: int = Field(default=2)
    simulation_mode: str = Field(default="auto")  # "auto", "true", "false"

    # Database (supports Supabase or standard Postgres DATABASE_URL/POSTGRES_URL)
    supabase_database_url: str = Field(default="")
    database_url: str = Field(default="")
    postgres_url: str = Field(default="")
    supabase_url: str = Field(default="")
    supabase_anon_key: str = Field(default="")
    supabase_service_role_key: str = Field(default="")
    local_sqlite_path: str = Field(default="mindcare_local.db")

    @property
    def effective_database_url(self) -> str:
        return (
            self.supabase_database_url.strip()
            or self.database_url.strip()
            or self.postgres_url.strip()
        )

    # Embeddings
    embedding_provider: str = Field(default="fastembed")  # "fastembed" or "hash"
    embedding_model: str = Field(default="BAAI/bge-small-en-v1.5")
    embedding_dim: int = Field(default=384)

    # Memory configuration
    working_memory_window: int = Field(default=8)
    episodic_summary_threshold: int = Field(default=3)
    memory_top_k: int = Field(default=4)
    memory_min_score: float = Field(default=0.25)
    memory_weight_semantic: float = Field(default=0.55)
    memory_weight_keyword: float = Field(default=0.25)
    memory_weight_recency: float = Field(default=0.20)

    # Recommendation weights
    rec_weight_expertise: float = Field(default=0.30)
    rec_weight_approach: float = Field(default=0.20)
    rec_weight_language: float = Field(default=0.15)
    rec_weight_availability: float = Field(default=0.15)
    rec_weight_budget_modality: float = Field(default=0.10)
    rec_weight_feedback: float = Field(default=0.10)

    @property
    def cors_origins(self) -> List[str]:
        return [o.strip() for o in self.allowed_origins.split(",") if o.strip()]

    def is_simulation(self, provider_key: str = "") -> bool:
        if self.simulation_mode.lower() == "true":
            return True
        if self.simulation_mode.lower() == "false":
            return False
        # In auto mode, simulate when the shared gateway key is absent
        return not bool(self.ai_gateway_api_key.strip())


@lru_cache()
def get_settings() -> Settings:
    return Settings()
