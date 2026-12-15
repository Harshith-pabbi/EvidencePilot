
from app.retrieval.hybrid_search import HybridRetriever

QUESTION = "What is the purpose of the position-wise feed-forward network?"

retriever = HybridRetriever()

queries = [
    QUESTION,
    "position-wise feed-forward network",
    "two linear transformations ReLU independently at each position",
    "feed forward network Transformer encoder",
    "FFN inner layer dimension 2048 position-wise",
]

for query in queries:
    print("\n" + "=" * 80)
    print("QUERY:", query)

    docs = retriever.search(
        query=query,
        top_k=10,
        candidate_k=20,
    )

    for rank, doc in enumerate(docs, start=1):
        chunk_id = doc.get("chunk_id", doc.get("id"))
        score = doc.get("score", doc.get("similarity", "N/A"))

        text = (
            doc.get("text")
            or doc.get("content")
            or doc.get("chunk")
            or ""
        )

        print(f"\nRank: {rank}")
        print("Chunk:", chunk_id)
        print("Score:", score)
        print("Text:", str(text)[:700])
