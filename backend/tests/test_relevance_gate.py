
import unittest

from app.generation.answer import RAGEngine


class TestRelevanceGate(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.engine = RAGEngine()

    def test_relevant_evidence_continues(self):
        chunks = [
            {"reranker_score": 5.03},
            {"reranker_score": 2.10},
        ]

        result = self.engine._evidence_relevance(chunks)

        self.assertEqual(result["decision"], "continue")

    def test_irrelevant_evidence_is_rejected(self):
        chunks = [
            {"reranker_score": -11.19},
            {"reranker_score": -11.22},
        ]

        result = self.engine._evidence_relevance(chunks)

        self.assertEqual(result["decision"], "reject")

    def test_borderline_score_continues(self):
        chunks = [
            {"reranker_score": -4.9},
        ]

        result = self.engine._evidence_relevance(chunks)

        self.assertEqual(result["decision"], "continue")

    def test_missing_scores_fall_back_safely(self):
        chunks = [
            {"text": "Evidence without a reranker score"}
        ]

        result = self.engine._evidence_relevance(chunks)

        self.assertEqual(result["decision"], "continue")
        self.assertEqual(
            result["reason"],
            "reranker_scores_unavailable",
        )

    def test_empty_chunks_fall_back_safely(self):
        result = self.engine._evidence_relevance([])

        self.assertEqual(result["decision"], "continue")
        self.assertIsNone(result["max_score"])


if __name__ == "__main__":
    unittest.main()
