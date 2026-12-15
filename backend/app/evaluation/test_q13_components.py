
from app.retrieval.hybrid_search import HybridRetriever, tokenize

QUESTION = "What is the purpose of the position-wise feed-forward network?"
TARGET = "chunk_14"

retriever = HybridRetriever()
candidate_k = 20

print("\n=== DENSE RETRIEVAL ===")
dense = retriever.vector_store.search(
    query=QUESTION,
    top_k=candidate_k
)

for rank, doc in enumerate(dense, 1):
    print(rank, doc.get("chunk_id"))

print("\n=== BM25 RETRIEVAL ===")
scores = retriever.bm25.get_scores(tokenize(QUESTION))
indices = sorted(
    range(len(scores)),
    key=lambda i: scores[i],
    reverse=True
)[:candidate_k]

for rank, idx in enumerate(indices, 1):
    print(rank, retriever.documents[idx].get("chunk_id"),
          round(float(scores[idx]), 4))

print("\n=== HYBRID RRF ===")
hybrid = retriever.search(
    query=QUESTION,
    top_k=20,
    candidate_k=candidate_k
)

for rank, doc in enumerate(hybrid, 1):
    print(rank, doc.get("chunk_id"),
          round(float(doc.get("score", 0)), 6))

print("\n=== TARGET CHUNK RANKS ===")

def find_rank(ids):
    try:
        return ids.index(TARGET) + 1
    except ValueError:
        return "Not in candidate list"

dense_ids = [d.get("chunk_id") for d in dense]
bm25_ids = [retriever.documents[i].get("chunk_id") for i in indices]
hybrid_ids = [d.get("chunk_id") for d in hybrid]

print("Dense rank:", find_rank(dense_ids))
print("BM25 rank:", find_rank(bm25_ids))
print("Hybrid rank:", find_rank(hybrid_ids))
