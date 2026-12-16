"""Cosine retrieval with optional maximal marginal relevance."""
from app.core.vector_store import Library
from app.schemas import Query, Source


def search(lib: Library, question: str, query: Query) -> list[Source]:
    """Rank candidates, optionally penalizing similarity to earlier selections."""
    filters = [{k: v} for k, v in (("doc_id", query.doc_id), ("subject", query.subject)) if v]
    where = {"$and": filters} if len(filters) == 2 else next(iter(filters), None)
    with lib.lock:
        count = lib.collection.count()
        if not count:
            return []
        rows = lib.collection.query(
            query_embeddings=lib.encoder.encode([question]), where=where,
            n_results=min(count, query.top_k * (4 if query.mmr else 1)),
            include=["documents", "metadatas", "distances"] + (["embeddings"] if query.mmr else []))
    hits = [Source(**m, snippet=t, score=round(1 - d, 6)) for m, t, d in zip(
        rows["metadatas"][0], rows["documents"][0], rows["distances"][0])]
    if not query.mmr or not hits:
        return hits
    vectors = rows["embeddings"][0]
    selected = [0]
    remaining = list(range(1, len(hits)))
    penalty = [-1.0] * len(hits)
    while remaining and len(selected) < query.top_k:
        for i in remaining:
            penalty[i] = max(penalty[i], float(vectors[i] @ vectors[selected[-1]]))
        best = max(remaining, key=lambda i: .7 * hits[i].score - .3 * penalty[i])
        selected.append(best)
        remaining.remove(best)
    return [hits[i] for i in selected]
