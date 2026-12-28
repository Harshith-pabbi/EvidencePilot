
import re
import threading

from rank_bm25 import BM25Okapi
from app.retrieval.vector_store import VectorStore


def tokenize(text: str) -> list[str]:
    return re.findall(r"\b[a-zA-Z0-9]+\b", text.lower())


class HybridRetriever:

    def __init__(self):
        self._lock = threading.RLock()
        self.vector_store = VectorStore()
        self.vector_store.load_index()
        self.set_corpus(self.vector_store.metadata)

    def set_corpus(self, documents: list[dict]) -> None:
        """Atomically refresh the in-memory corpus and BM25 index."""
        with self._lock:
            self.documents = list(documents)
            tokenized_corpus = [
                tokenize(doc.get("text", ""))
                for doc in self.documents
            ]
            self.bm25 = BM25Okapi(tokenized_corpus) if tokenized_corpus else None

    def search(
        self,
        query: str,
        top_k: int = 5,
        candidate_k: int = 10,
        rrf_k: int = 60
    ) -> list[dict]:

        if not query.strip():
            raise ValueError("Query cannot be empty")

        with self._lock:
            if not self.documents or self.bm25 is None:
                return []

            candidate_k = min(candidate_k, len(self.documents))

            dense_results = self.vector_store.search(
                query=query,
                top_k=candidate_k
            )

            bm25_scores = self.bm25.get_scores(tokenize(query))

            bm25_indices = sorted(
                range(len(bm25_scores)),
                key=lambda idx: bm25_scores[idx],
                reverse=True
            )[:candidate_k]

            bm25_results = [
                self.documents[idx].copy()
                for idx in bm25_indices
            ]

        fused_scores = {}
        result_map = {}

        for rank, doc in enumerate(dense_results, start=1):
            doc_id = doc["chunk_id"]

            fused_scores[doc_id] = (
                fused_scores.get(doc_id, 0)
                + 1 / (rrf_k + rank)
            )

            result_map[doc_id] = doc.copy()

        for rank, doc in enumerate(bm25_results, start=1):
            doc_id = doc["chunk_id"]

            fused_scores[doc_id] = (
                fused_scores.get(doc_id, 0)
                + 1 / (rrf_k + rank)
            )

            result_map[doc_id] = doc.copy()

        ranked_ids = sorted(
            fused_scores,
            key=fused_scores.get,
            reverse=True
        )

        results = []

        for doc_id in ranked_ids[:top_k]:
            result = result_map[doc_id]
            result["score"] = fused_scores[doc_id]
            result["retrieval_method"] = "hybrid_rrf"
            results.append(result)

        return results
