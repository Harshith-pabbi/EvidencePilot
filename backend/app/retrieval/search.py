
from app.retrieval.vector_store import VectorStore


def main():

    store = VectorStore()

    store.load_index()

    print("\nEvidencePilot Semantic Search")
    print("Type 'exit' to quit\n")

    while True:

        query = input("Question: ").strip()

        if query.lower() == "exit":
            break

        results = store.search(
            query=query,
            top_k=5
        )

        print("\nRetrieved Evidence\n")

        for rank, result in enumerate(
            results,
            start=1
        ):

            print("=" * 60)

            print(f"Rank: {rank}")
            print(f"Score: {result['score']:.4f}")
            print(f"Source: {result['source']}")
            print(f"Page: {result['page']}")
            print(f"Chunk: {result['chunk_id']}")

            print("\nText:")
            print(result["text"][:1000])

        print()


if __name__ == "__main__":
    main()
