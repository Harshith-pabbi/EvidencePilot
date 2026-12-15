
from sentence_transformers import CrossEncoder


class CrossEncoderReranker:

    def __init__(
        self,
        model_name="cross-encoder/ms-marco-MiniLM-L-6-v2"
    ):
        self.model = CrossEncoder(model_name)

    def score_documents(self, query, documents):
        if not query.strip():
            raise ValueError("Query cannot be empty")

        if not documents:
            return []

        pairs = [
            (query, document.get("text", ""))
            for document in documents
        ]

        scores = self.model.predict(pairs)

        ranked = []

        for document, score in zip(documents, scores):
            item = document.copy()
            item["reranker_score"] = float(score)
            ranked.append(item)

        ranked.sort(
            key=lambda x: x["reranker_score"],
            reverse=True
        )

        return ranked

    
    def rerank_preserving_hybrid(
        self,
        query,
        documents,
        top_k=5,
        preserve_hybrid_top_n=2
    ):
        """
        Rerank hybrid candidates with a cross-encoder.
        Preserve a minimum number of top hybrid candidates,
        then fill remaining slots using reranker scores.
        """

        if not documents:
            return []

        scored = self.score_documents(query, documents)

        preserve_count = min(
            preserve_hybrid_top_n,
            top_k,
            len(documents)
        )

        preserved_ids = {
            doc["chunk_id"]
            for doc in documents[:preserve_count]
        }

        selected = []
        selected_ids = set()

        # Preserve the strongest initial hybrid candidates.
        for doc in scored:
            if doc["chunk_id"] in preserved_ids:
                selected.append(doc)
                selected_ids.add(doc["chunk_id"])

        # Fill remaining slots with highest reranker scores.
        for doc in scored:
            if doc["chunk_id"] not in selected_ids:
                selected.append(doc)
                selected_ids.add(doc["chunk_id"])

            if len(selected) >= top_k:
                break

        # Sort final selected results by cross-encoder relevance.
        selected.sort(
            key=lambda x: x["reranker_score"],
            reverse=True
        )

        return selected[:top_k]

