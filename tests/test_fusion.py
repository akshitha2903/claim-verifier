from app.rag.fusion import reciprocal_rank_fusion


def test_reciprocal_rank_fusion_prefers_overlap() -> None:
    dense = [(1, 0.9), (2, 0.8), (3, 0.7)]
    sparse = [(2, 5.0), (4, 4.0), (1, 3.0)]
    fused = reciprocal_rank_fusion([dense, sparse], top_k=3)
    ids = [chunk_id for chunk_id, _ in fused]
    assert ids[0] in {1, 2}
    assert len(fused) == 3
