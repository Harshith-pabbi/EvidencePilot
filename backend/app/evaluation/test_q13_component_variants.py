
from app.retrieval.hybrid_search import HybridRetriever, tokenize

TARGET = "chunk_14"

QUERIES = [
    "What is the purpose of the position-wise feed-forward network?",
    "position-wise fully connected feed-forward network Transformer encoder",
    "two linear transformations ReLU activation independently at each position",
    "FFN(x) two linear transformations inner layer dimension 2048",
    "position-wise feed-forward network applied to each position separately",
]

retriever = HybridRetriever()
k = 20

for query in QUERIES:
    print("\n" + "=" * 80)
    print("QUERY:", query)

    dense = retriever.vector_store.search(query=query, top_k=k)
    dense_ids = [d.get("chunk_id") for d in dense]

    scores = retriever.bm25.get_scores(tokenize(query))
    indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )[:k]

    bm25_ids = [
        retriever.documents[i].get("chunk_id")
        for i in indices
    ]

    hybrid = retriever.search(
        query=query,
        top_k=k,
        candidate_k=k
    )
    hybrid_ids = [d.get("chunk_id") for d in hybrid]

    def rank(ids):
        return ids.index(TARGET) + 1 if TARGET in ids else "MISS"

    print("Dense rank:", rank(dense_ids))
    print("BM25 rank:", rank(bm25_ids))
    print("Hybrid rank:", rank(hybrid_ids))
