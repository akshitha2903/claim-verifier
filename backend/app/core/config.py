from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_env: str = "dev"
    log_level: str = "INFO"

    postgres_user: str = "veritas"
    postgres_password: str = "veritas"
    postgres_db: str = "veritas"
    postgres_host: str = "localhost"
    postgres_port: int = 5432

    redis_host: str = "localhost"
    redis_port: int = 6379

    groq_api_key: str = ""
    google_api_key: str = ""
    groq_base_url: str = "https://api.groq.com/openai/v1"
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    gemini_embedding_model: str = "gemini-embedding-001"

    # Per-task routing (set in .env)
    decompose_provider: str = "groq"
    decompose_model: str = "openai/gpt-oss-120b"
    verify_provider: str = "gemini"
    verify_model: str = "gemini-2.5-flash"
    adjudicate_provider: str = "gemini"
    adjudicate_model: str = "gemini-2.5-flash"

    # Optional failover targets (only used when gateway_failover_enabled=true)
    decompose_failover_provider: str = ""
    decompose_failover_model: str = ""
    verify_failover_provider: str = ""
    verify_failover_model: str = ""
    adjudicate_failover_provider: str = ""
    adjudicate_failover_model: str = ""
    gateway_failover_enabled: bool = False

    # Groq request options
    groq_temperature: float = 1.0
    groq_top_p: float = 1.0
    groq_max_completion_tokens: int = 1024
    groq_reasoning_effort: str = "medium"

    gateway_timeout_seconds: float = 60.0
    gateway_max_retries: int = 3
    backoff_base_seconds: float = 0.5
    backoff_max_seconds: float = 8.0
    circuit_breaker_failures: int = 5
    circuit_breaker_recovery_seconds: float = 30.0
    rate_limit_per_minute: int = 60
    cache_similarity_threshold: float = 0.92

    @property
    def postgres_dsn(self) -> str:
        return (
            f"postgresql+asyncpg://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()
