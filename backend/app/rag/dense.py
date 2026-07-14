from qdrant_client import AsyncQdrantClient
from qdrant_client.http import models as qmodels

from app.core.config import Settings


async def ensure_collection(client: AsyncQdrantClient, settings: Settings) -> None:
    exists = await client.collection_exists(settings.qdrant_collection)
    if exists:
        return
    await client.create_collection(
        collection_name=settings.qdrant_collection,
        vectors_config=qmodels.VectorParams(
            size=settings.qdrant_vector_size,
            distance=qmodels.Distance.COSINE,
        ),
    )


async def list_indexed_chunk_ids(
    client: AsyncQdrantClient,
    settings: Settings,
) -> set[int]:
    if not await client.collection_exists(settings.qdrant_collection):
        return set()
    ids: set[int] = set()
    offset = None
    while True:
        points, offset = await client.scroll(
            collection_name=settings.qdrant_collection,
            limit=256,
            offset=offset,
            with_payload=False,
            with_vectors=False,
        )
        ids.update(int(point.id) for point in points)
        if offset is None:
            break
    return ids


async def upsert_vectors(
    client: AsyncQdrantClient,
    settings: Settings,
    chunk_ids: list[int],
    vectors: list[list[float]],
    payloads: list[dict[str, str | int]],
) -> None:
    await ensure_collection(client, settings)
    points = [
        qmodels.PointStruct(id=chunk_id, vector=vector, payload=payload)
        for chunk_id, vector, payload in zip(chunk_ids, vectors, payloads, strict=True)
    ]
    await client.upsert(collection_name=settings.qdrant_collection, points=points)


async def search_dense(
    client: AsyncQdrantClient,
    settings: Settings,
    query_vector: list[float],
    top_k: int,
) -> list[tuple[int, float]]:
    await ensure_collection(client, settings)
    response = await client.query_points(
        collection_name=settings.qdrant_collection,
        query=query_vector,
        limit=top_k,
        with_payload=False,
    )
    return [(int(point.id), float(point.score)) for point in response.points]
