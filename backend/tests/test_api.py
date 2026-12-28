import math
import unittest

import httpx
from fastapi.testclient import TestClient
from groq import (
    APIConnectionError,
    APITimeoutError,
    AuthenticationError,
    RateLimitError,
)

import app.main as main_module


class FakeEngine:
    def __init__(self, result=None, error=None):
        self._result = result
        self._error = error
        self.last_question = None

    def answer(self, question: str):
        self.last_question = question
        if self._error is not None:
            raise self._error
        return self._result


class TestAskAPI(unittest.TestCase):
    def setUp(self):
        self.previous_engine = getattr(
            main_module.app.state, "rag_engine", None
        )
        # Skip lifespan startup so tests remain fast and offline.
        self.client = TestClient(main_module.app)

    def tearDown(self):
        main_module.app.state.rag_engine = self.previous_engine

    def test_root_endpoint(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["docs"], "/docs")

    def test_health_endpoint(self):
        main_module.app.state.rag_engine = FakeEngine()
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "healthy")
        self.assertTrue(data["engine_ready"])

    def test_ask_returns_full_verification_metadata(self):
        fake = FakeEngine(
            result={
                "answer": "The Transformer uses self-attention [Source 1].",
                "citations": [
                    {
                        "source_index": 1,
                        "source": "1706.03762v7.pdf",
                        "page": 2,
                        "chunk_id": "chunk_4",
                    }
                ],
                "retrieved_chunks": [
                    {
                        "chunk_id": "chunk_4",
                        "source": "1706.03762v7.pdf",
                        "page": 2,
                        "text": "The Transformer relies entirely on self-attention.",
                        "score": 0.032,
                        "retrieval_method": "hybrid_rrf",
                        "reranker_score": 4.5,
                        "internal_secret": "must-not-leak",
                    }
                ],
                "citation_validation": {
                    "valid": True,
                    "referenced_sources": [1],
                    "invalid_sources": [],
                    "has_citations": True,
                },
                "groundedness": {
                    "claims": [
                        {
                            "claim": "The Transformer uses self-attention.",
                            "citations": [1],
                            "verdict": "supported",
                            "reason": "Direct match in Source 1.",
                        }
                    ],
                    "overall": "supported",
                    "summary": "All claims supported.",
                    "claim_count": 1,
                    "supported_claim_count": 1,
                    "supported_claim_ratio": 1.0,
                },
                "verification_status": "judge_passed",
                "regeneration_attempts": 1,
                "relevance": {
                    "decision": "continue",
                    "reason": "potentially_relevant_evidence",
                    "max_score": 4.5,
                    "threshold": -5.0,
                    "partial_evidence": False,
                    "total_chunk_count": 1,
                    "valid_score_count": 1,
                    "relevant_chunk_count": 1,
                    "missing_score_count": 0,
                    "invalid_score_count": 0,
                },
            }
        )
        main_module.app.state.rag_engine = fake

        response = self.client.post(
            "/ask",
            json={"question": "  What is the Transformer architecture?  "},
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            fake.last_question, "What is the Transformer architecture?"
        )

        body = response.json()
        self.assertEqual(body["verification_status"], "judge_passed")
        self.assertEqual(body["regeneration_attempts"], 1)
        self.assertTrue(body["citation_validation"]["valid"])
        self.assertEqual(body["groundedness"]["overall"], "supported")
        self.assertEqual(body["relevance"]["decision"], "continue")
        self.assertEqual(len(body["citations"]), 1)
        self.assertNotIn("internal_secret", body["retrieved_chunks"][0])

    def test_ask_handles_missing_optional_metadata_and_nan_scores(self):
        main_module.app.state.rag_engine = FakeEngine(
            result={
                "answer": "I could not find relevant evidence.",
                "citations": [],
                "retrieved_chunks": [
                    {
                        "chunk_id": "chunk_0",
                        "source": "doc.pdf",
                        "page": 1,
                        "text": "Sample text",
                        "reranker_score": math.nan,
                        "score": math.inf,
                    }
                ],
                "relevance": {
                    "decision": "reject",
                    "reason": "invalid_reranker_scores",
                    "max_score": math.nan,
                    "threshold": -5.0,
                },
            }
        )

        response = self.client.post(
            "/ask", json={"question": "Unrelated question?"}
        )
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertIsNone(body["citation_validation"])
        self.assertIsNone(body["groundedness"])
        self.assertIsNone(body["verification_status"])
        self.assertEqual(body["regeneration_attempts"], 0)
        self.assertIsNone(body["retrieved_chunks"][0]["reranker_score"])
        self.assertIsNone(body["retrieved_chunks"][0]["score"])
        self.assertIsNone(body["relevance"]["max_score"])

    def test_ask_rejects_empty_and_whitespace_questions(self):
        main_module.app.state.rag_engine = FakeEngine()

        for payload in (
            {"question": ""},
            {"question": "   "},
            {"question": "hi"},
            {},
        ):
            with self.subTest(payload=payload):
                response = self.client.post("/ask", json=payload)
                self.assertEqual(response.status_code, 422)

    def test_ask_returns_503_when_engine_not_initialized(self):
        main_module.app.state.rag_engine = None
        response = self.client.post(
            "/ask", json={"question": "What is attention?"}
        )
        self.assertEqual(response.status_code, 503)

    def test_ask_returns_500_without_leaking_exception_details(self):
        main_module.app.state.rag_engine = FakeEngine(
            error=RuntimeError("GROQ_API_KEY=secret-value failed")
        )
        response = self.client.post(
            "/ask", json={"question": "What is attention?"}
        )
        self.assertEqual(response.status_code, 500)
        self.assertNotIn("secret-value", response.text)
        self.assertEqual(
            response.json()["detail"],
            "Question processing failed. Check server logs.",
        )

    def test_ask_maps_groq_provider_errors_safely(self):
        req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
        cases = [
            (
                AuthenticationError(
                    "Invalid key gsk_secret",
                    response=httpx.Response(401, request=req),
                    body=None,
                ),
                502,
                "authentication",
            ),
            (
                RateLimitError(
                    "Too many requests",
                    response=httpx.Response(429, request=req),
                    body=None,
                ),
                429,
                "rate limit",
            ),
            (APITimeoutError(request=req), 504, "timed out"),
            (APIConnectionError(request=req), 503, "temporarily unavailable"),
        ]

        for error, expected_status, expected_phrase in cases:
            with self.subTest(error=type(error).__name__):
                main_module.app.state.rag_engine = FakeEngine(error=error)
                resp = self.client.post(
                    "/ask", json={"question": "What is attention?"}
                )
                self.assertEqual(resp.status_code, expected_status)
                self.assertIn(expected_phrase, resp.json()["detail"].lower())
                self.assertNotIn("gsk_secret", resp.text)

    def test_ask_rejects_invalid_json_and_wrong_field_types(self):
        main_module.app.state.rag_engine = FakeEngine()
        bad_type = self.client.post("/ask", json={"question": 12345})
        self.assertEqual(bad_type.status_code, 422)
        bad_json = self.client.post(
            "/ask",
            content="{not valid json",
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(bad_json.status_code, 422)

    def test_ask_abstention_payload_serializes_cleanly(self):
        main_module.app.state.rag_engine = FakeEngine(
            result={
                "answer": "I could not find sufficiently relevant evidence.",
                "citations": [],
                "retrieved_chunks": [],
                "citation_validation": {
                    "valid": False,
                    "referenced_sources": [],
                    "invalid_sources": [],
                    "has_citations": False,
                },
                "groundedness": None,
                "verification_status": "insufficient_relevance",
                "regeneration_attempts": 0,
                "relevance": {
                    "decision": "reject",
                    "reason": "all_retrieved_evidence_low_relevance",
                    "max_score": -11.2,
                    "threshold": -5.0,
                },
            }
        )

        response = self.client.post(
            "/ask",
            json={"question": "What is the population of Hyderabad in 2026?"},
        )
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(
            body["verification_status"], "insufficient_relevance"
        )
        self.assertEqual(body["citations"], [])
        self.assertEqual(body["relevance"]["max_score"], -11.2)


if __name__ == "__main__":
    unittest.main()
