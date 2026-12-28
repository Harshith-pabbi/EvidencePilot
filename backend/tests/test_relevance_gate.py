import math
import unittest

from app.generation.answer import MIN_RELEVANCE_SCORE, RAGEngine


class TestRelevanceGate(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        # Use an uninitialized instance so unit tests stay fast and offline.
        cls.engine = RAGEngine.__new__(RAGEngine)

    def test_relevant_evidence_continues(self):
        chunks = [
            {"reranker_score": 5.03},
            {"reranker_score": 2.10},
        ]

        result = self.engine._evidence_relevance(chunks)

        self.assertEqual(result["decision"], "continue")
        self.assertEqual(result["reason"], "potentially_relevant_evidence")
        self.assertFalse(result["partial_evidence"])
        self.assertAlmostEqual(result["max_score"], 5.03)
        self.assertEqual(result["threshold"], MIN_RELEVANCE_SCORE)

    def test_irrelevant_evidence_is_rejected(self):
        chunks = [
            {"reranker_score": -11.19},
            {"reranker_score": -11.22},
        ]

        result = self.engine._evidence_relevance(chunks)

        self.assertEqual(result["decision"], "reject")
        self.assertEqual(result["reason"], "all_retrieved_evidence_low_relevance")
        self.assertFalse(result["partial_evidence"])
        self.assertAlmostEqual(result["max_score"], -11.19)

    def test_exact_threshold_score_is_rejected(self):
        chunks = [{"reranker_score": MIN_RELEVANCE_SCORE}]

        result = self.engine._evidence_relevance(chunks)

        self.assertEqual(result["decision"], "reject")
        self.assertEqual(result["reason"], "all_retrieved_evidence_low_relevance")

    def test_borderline_score_above_threshold_continues(self):
        chunks = [{"reranker_score": -4.9}]

        result = self.engine._evidence_relevance(chunks)

        self.assertEqual(result["decision"], "continue")
        self.assertFalse(result["partial_evidence"])

    def test_missing_scores_fail_closed(self):
        chunks = [
            {"text": "Evidence without a reranker score"},
            {"text": "Score explicitly none", "reranker_score": None},
        ]

        result = self.engine._evidence_relevance(chunks)

        self.assertEqual(result["decision"], "reject")
        self.assertEqual(result["reason"], "reranker_scores_unavailable")
        self.assertIsNone(result["max_score"])
        self.assertEqual(result["missing_score_count"], 2)

    def test_empty_chunks_fail_closed(self):
        result = self.engine._evidence_relevance([])

        self.assertEqual(result["decision"], "reject")
        self.assertEqual(result["reason"], "no_retrieved_chunks")
        self.assertIsNone(result["max_score"])
        self.assertEqual(result["total_chunk_count"], 0)

    def test_non_finite_scores_fail_closed(self):
        for bad_score in (math.nan, math.inf, -math.inf):
            with self.subTest(bad_score=bad_score):
                result = self.engine._evidence_relevance(
                    [{"reranker_score": bad_score}]
                )
                self.assertEqual(result["decision"], "reject")
                self.assertEqual(result["reason"], "invalid_reranker_scores")
                self.assertIsNone(result["max_score"])
                self.assertEqual(result["invalid_score_count"], 1)

    def test_non_numeric_and_bool_scores_fail_closed(self):
        for bad_score in ("5.0", True, False, [], {}):
            with self.subTest(bad_score=bad_score):
                result = self.engine._evidence_relevance(
                    [{"reranker_score": bad_score}]
                )
                self.assertEqual(result["decision"], "reject")
                self.assertEqual(result["reason"], "invalid_reranker_scores")
                self.assertIsNone(result["max_score"])

    def test_mixed_relevant_and_irrelevant_chunks_mark_partial_evidence(self):
        chunks = [
            {"reranker_score": 3.5},
            {"reranker_score": -9.0},
        ]

        result = self.engine._evidence_relevance(chunks)

        self.assertEqual(result["decision"], "continue")
        self.assertEqual(result["reason"], "partial_relevant_evidence")
        self.assertTrue(result["partial_evidence"])
        self.assertEqual(result["relevant_chunk_count"], 1)
        self.assertEqual(result["total_chunk_count"], 2)

    def test_answer_abstains_without_llm_call_on_low_relevance(self):
        engine = RAGEngine.__new__(RAGEngine)
        engine.retrieve = lambda question, top_k=5, candidate_k=15: [
            {
                "text": "Irrelevant text",
                "source": "paper.pdf",
                "page": 1,
                "chunk_id": "c1",
                "reranker_score": -11.19,
            }
        ]
        llm_called = False

        def fail_generate(*args, **kwargs):
            nonlocal llm_called
            llm_called = True
            raise AssertionError("LLM must not be called for low-relevance evidence")

        engine._generate = fail_generate

        result = engine.answer("What is the current population of Hyderabad in 2026?")

        self.assertFalse(llm_called)
        self.assertEqual(result["verification_status"], "insufficient_relevance")
        self.assertEqual(result["cited_sources"], [])
        self.assertEqual(result["relevance"]["decision"], "reject")
        self.assertAlmostEqual(result["relevance"]["max_score"], -11.19)

    def test_answer_abstains_on_empty_chunks(self):
        engine = RAGEngine.__new__(RAGEngine)
        engine.retrieve = lambda question, top_k=5, candidate_k=15: []
        generate_called = False

        def fail_generate(*args, **kwargs):
            nonlocal generate_called
            generate_called = True
            return "Should not generate"

        engine._generate = fail_generate

        result = engine.answer("Any question?")

        self.assertFalse(generate_called)
        self.assertEqual(result["verification_status"], "no_evidence")
        self.assertEqual(result["citations"], [])
        self.assertEqual(result["retrieved_chunks"], [])
        self.assertEqual(result["relevance"]["decision"], "reject")
        self.assertEqual(result["relevance"]["reason"], "no_retrieved_chunks")

    def test_answer_abstains_on_missing_or_invalid_scores(self):
        engine = RAGEngine.__new__(RAGEngine)
        engine.retrieve = lambda question, top_k=5, candidate_k=15: [
            {"text": "No score chunk", "chunk_id": "c1", "page": 1}
        ]
        engine._generate = lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("Should not generate when scores are missing")
        )

        result = engine.answer("Question with missing score?")

        self.assertEqual(
            result["verification_status"], "invalid_relevance_scores"
        )
        self.assertEqual(result["citations"], [])
        self.assertEqual(result["relevance"]["decision"], "reject")

    def test_answer_handles_retrieval_failure(self):
        engine = RAGEngine.__new__(RAGEngine)

        def broken_retrieve(question, top_k=5, candidate_k=15):
            raise RuntimeError("FAISS index unavailable")

        engine.retrieve = broken_retrieve

        result = engine.answer("Question during retrieval failure?")

        self.assertEqual(result["verification_status"], "retrieval_failure")
        self.assertEqual(result["citations"], [])
        self.assertEqual(result["retrieved_chunks"], [])
        self.assertEqual(result["relevance"]["reason"], "retrieval_failure")

    def test_answer_generates_with_valid_evidence_and_partial_note(self):
        engine = RAGEngine.__new__(RAGEngine)
        captured_contexts = []

        engine.retrieve = lambda question, top_k=5, candidate_k=15: [
            {
                "text": "The Transformer uses self-attention.",
                "source": "paper.pdf",
                "page": 1,
                "chunk_id": "chunk_1",
                "reranker_score": 4.2,
            },
            {
                "text": "Unrelated table fragment.",
                "source": "paper.pdf",
                "page": 12,
                "chunk_id": "chunk_99",
                "reranker_score": -8.5,
            },
        ]

        def fake_generate(question, context, correction_feedback=None):
            captured_contexts.append(context)
            return "The Transformer uses self-attention [Source 1]."

        engine._generate = fake_generate
        engine._evaluate_groundedness = lambda answer, citations, chunks: {
            "claims": [
                {
                    "claim": "The Transformer uses self-attention.",
                    "citations": [1],
                    "verdict": "supported",
                }
            ],
            "overall": "supported",
            "summary": "Supported by Source 1.",
            "claim_count": 1,
            "supported_claim_count": 1,
            "supported_claim_ratio": 1.0,
        }

        result = engine.answer("What does the Transformer use?")

        self.assertEqual(result["verification_status"], "judge_passed")
        self.assertTrue(result["citation_validation"]["valid"])
        self.assertTrue(result["relevance"]["partial_evidence"])
        self.assertIn("Evidence note:", captured_contexts[0])
        self.assertEqual(result["regeneration_attempts"], 0)


if __name__ == "__main__":
    unittest.main()
