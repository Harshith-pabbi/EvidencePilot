
from app.retrieval.hybrid_search import HybridRetriever

QUESTION = "What is the purpose of the position-wise feed-forward network?"

EXPANSIONS = [
    QUESTION,
    "position-wise fully connected feed-forward network Transformer encoder",
    "two linear transformations ReLU activation independently at each position",
    "FFN(x) two linear transformations inner layer dimension 2048",
    "position-wise feed-forward network applied to each position separately",
]

retriever = HybridRetriever()

for query in EXPANSIONS:
    print("\n" + "=" * 80)
    print("QUERY:", query)

    docs = retriever.search(
        query=query,
        top_k=10,
        candidate_k=20,
    )

    for rank, doc in enumerate(docs, start=1):
        chunk_id = doc.get("chunk_id", doc.get("id"))
        text = (
            doc.get("text")
            or doc.get("content")
            or doc.get("chunk")
            or ""
        )

        print(f"\nRank {rank}: {chunk_id}")
        print(str(text)[:500])
