
from app.generation.answer import RAGEngine

engine = RAGEngine()

questions = [
    "What is the Transformer architecture?",
    "How does multi-head attention work?",
    "What is the current population of Hyderabad in 2026?",
    "Explain the role of dropout in the Transformer paper"
]

for question in questions:
    print("\n" + "=" * 80)
    print("QUESTION:", question)

    documents = engine.retrieve(
        question,
        top_k=5,
        candidate_k=15
    )

    for doc in documents:
        print({
            "chunk_id": doc.get("chunk_id"),
            "page": doc.get("page"),
            "hybrid_score": doc.get("score"),
            "reranker_score": doc.get("reranker_score"),
            "text": doc.get("text", "")[:180]
        })
