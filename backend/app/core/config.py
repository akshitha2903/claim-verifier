from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_env: str = "dev"
    log_level: str = "INFO"
    app_port: int = 7342

    postgres_user: str = "veritas"
    postgres_password: str = "veritas"
    postgres_db: str = "veritas"
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_ssl: bool = False  # set true for hosted Postgres (e.g. Neon) that requires SSL

    redis_host: str = "localhost"
    redis_port: int = 6379
    redis_password: str = ""  # set for hosted Redis (e.g. Upstash)
    redis_tls: bool = False  # set true for hosted Redis that requires TLS (e.g. Upstash)

    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    qdrant_api_key: str = ""  # set for Qdrant Cloud
    qdrant_https: bool = False  # set true for Qdrant Cloud
    qdrant_collection: str = "fever_chunks"
    qdrant_collection_local: str = "fever_chunks_local"
    qdrant_vector_size: int = 3072
    qdrant_vector_size_local: int = 768

    # RAG retrieval (Phase 2)
    rag_chunk_size: int = 3
    rag_top_k_dense: int = 20
    rag_top_k_sparse: int = 20
    rag_top_k_fusion: int = 20
    rag_top_k_rerank: int = 10
    rag_embedding_backend: str = "remote"
    rag_embedding_model: str = "gemini-embedding-001"
    rag_local_embedding_model: str = "all-MiniLM-L6-v2"
    rag_reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    rag_use_query_rewrite: bool = True
    rag_max_retrieval_attempts: int = 3
    fever_subset_size: int = 2000

    groq_api_key: str = ""
    google_api_key: str = ""
    groq_base_url: str = "https://api.groq.com/openai/v1"
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    gemini_embedding_model: str = "gemini-embedding-001"

    # Per-task routing (set in .env)
    # gemini-2.5-flash-lite is Google's cheapest tier ($0.10/$0.40 per 1M tokens) —
    # used for high-volume/simple tasks. gemini-2.5-flash ($0.30/$2.50 per 1M) is
    # the next cheapest tier up, used where slightly stronger reasoning helps.
    decompose_provider: str = "gemini"
    decompose_model: str = "gemini-2.5-flash-lite"
    verify_provider: str = "gemini"
    verify_model: str = "gemini-2.5-flash"
    verify_secondary_provider: str = "gemini"
    verify_secondary_model: str = "gemini-2.5-flash-lite"
    adjudicate_provider: str = "gemini"
    adjudicate_model: str = "gemini-2.5-flash"
    gate_provider: str = "gemini"
    gate_model: str = "gemini-2.5-flash-lite"

    # Optional failover targets (only used when gateway_failover_enabled=true)
    decompose_failover_provider: str = ""
    decompose_failover_model: str = ""
    verify_failover_provider: str = ""
    verify_failover_model: str = ""
    adjudicate_failover_provider: str = ""
    adjudicate_failover_model: str = ""
    gate_failover_provider: str = ""
    gate_failover_model: str = ""
    gateway_failover_enabled: bool = False

    # Semantic cache toggles per task type
    cache_enabled_decompose: bool = False
    cache_enabled_verify: bool = False
    cache_enabled_adjudicate: bool = False
    cache_enabled_retrieve: bool = False
    cache_enabled_gate: bool = False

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

    # Observability — Langfuse
    langfuse_secret_key: str = ""
    langfuse_public_key: str = ""
    langfuse_base_url: str = "https://cloud.langfuse.com"

    @property
    def postgres_dsn(self) -> str:
        dsn = (
            f"postgresql+asyncpg://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )
        if self.postgres_ssl:
            dsn += "?ssl=true"
        return dsn


@lru_cache
def get_settings() -> Settings:
    return Settings()
