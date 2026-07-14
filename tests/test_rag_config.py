from app.core.config import Settings


def test_rag_settings_defaults() -> None:
    settings = Settings(_env_file=None)
    assert settings.qdrant_port == 6333
    assert settings.qdrant_collection == "fever_chunks"
    assert settings.rag_top_k_rerank == 10
    assert settings.fever_subset_size == 2000

