
from app.retrieval.vector_store import VectorStore


def main():
    store = VectorStore()
    store.load_index()

    queries = [
        "Why does the Transformer use positional encodings?",
        "Why must positional information be added to Transformer inputs?",
        "How does the Transformer represent the order of tokens?",
        "What information is injected because the model has no recurrence or convolution?",
        "How does the Transformer know the relative or absolute positions of tokens?"
    ]

    for query in queries:
        print("\n" + "=" * 80)
        print("QUERY:", query)

        results = store.search(query, top_k=5)

        for rank, result in enumerate(results, start=1):
            print(
                f"{rank}. {result.get('chunk_id')} | "
                f"{result.get('text', '')[:180]}"
            )


if __name__ == "__main__":
    main()
