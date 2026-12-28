import unittest

from fastapi.testclient import TestClient

import app.main as main_module
from app.generation.answer import (
    RAGEngine,
    extract_citation_indices,
    validate_citations,
)


def _sample_chunks(count=5):
    return [
        {
            "text": f"Passage {i} about the Transformer architecture.",
            "source": "1706.03762v7.pdf",
            "page": i,
            "chunk_id": f"chunk_{i}",
            "reranker_score": 5.0 - i * 0.5,
        }
        for i in range(1, count + 1)
    ]


def _supported_judge(answer, citations, chunks):
    return {
        "claims": [
            {
                "claim": "Supported claim.",
                "citations": [1],
                "verdict": "supported",
                "reason": "Direct match.",
            }
        ],
        "overall": "supported",
        "summary": "All claims supported.",
        "claim_count": 1,
        "supported_claim_count": 1,
        "supported_claim_ratio": 1.0,
    }


class TestCitationValidation(unittest.TestCase):
    def test_valid_explicit_source_citations_including_fullwidth(self):
        answer = "Claim A [Source 1]. Claim B 【Source\u00a03】."
        result = validate_citations(answer, 5)

        self.assertTrue(result["valid"])
        self.assertTrue(result["has_citations"])
        self.assertEqual(result["referenced_sources"], [1, 3])
        self.assertEqual(result["valid_sources"], [1, 3])
        self.assertEqual(result["invalid_sources"], [])
        self.assertEqual(result["unused_sources"], [2, 4, 5])

    def test_valid_compact_numeric_inline_citations(self):
        answer = "Point one [1]. Point two [2]. Point three [4]."
        result = validate_citations(answer, 5)

        self.assertTrue(result["valid"])
        self.assertTrue(result["has_citations"])
        self.assertEqual(result["referenced_sources"], [1, 2, 4])
        self.assertEqual(result["valid_sources"], [1, 2, 4])
        self.assertEqual(result["invalid_sources"], [])
        self.assertEqual(result["unused_sources"], [3, 5])

    def test_multiple_citations_in_single_bracket_and_duplicates(self):
        answer = "Combined [1, 2] and [Source 1, 3] and [2][2] and 【4, 5】."
        result = validate_citations(answer, 5)

        self.assertTrue(result["valid"])
        self.assertEqual(result["referenced_sources"], [1, 2, 3, 4, 5])
        self.assertEqual(result["valid_sources"], [1, 2, 3, 4, 5])
        self.assertEqual(result["unused_sources"], [])

    def test_missing_citation_markers(self):
        result = validate_citations("Answer without any citations.", 5)

        self.assertFalse(result["valid"])
        self.assertFalse(result["has_citations"])
        self.assertEqual(result["referenced_sources"], [])
        self.assertEqual(result["valid_sources"], [])
        self.assertEqual(result["invalid_sources"], [])
        self.assertEqual(result["unused_sources"], [1, 2, 3, 4, 5])

    def test_unknown_and_out_of_range_citations(self):
        result = validate_citations("Claim [0] and [6] and [Source 99].", 5)

        self.assertFalse(result["valid"])
        self.assertTrue(result["has_citations"])
        self.assertEqual(result["referenced_sources"], [0, 6, 99])
        self.assertEqual(result["valid_sources"], [])
        self.assertEqual(result["invalid_sources"], [0, 6, 99])
        self.assertEqual(result["unused_sources"], [1, 2, 3, 4, 5])

    def test_mixed_valid_and_invalid_citations(self):
        result = validate_citations("Claim A [2] and Claim B [9].", 5)

        self.assertFalse(result["valid"])
        self.assertTrue(result["has_citations"])
        self.assertEqual(result["referenced_sources"], [2, 9])
        self.assertEqual(result["valid_sources"], [2])
        self.assertEqual(result["invalid_sources"], [9])
        self.assertEqual(result["unused_sources"], [1, 3, 4, 5])

    def test_ignores_markdown_links_and_identifier_subscripts(self):
        answer = "See arr[0] and [1](https://example.com) with no citation."
        self.assertEqual(extract_citation_indices(answer), [])
        result = validate_citations(answer, 5)
        self.assertFalse(result["has_citations"])


class TestEngineAndAPICitationConsistency(unittest.TestCase):
    def test_numeric_citations_pass_without_retry_and_separate_unused_sources(self):
        engine = RAGEngine.__new__(RAGEngine)
        engine.retrieve = lambda question, top_k=5, candidate_k=15: _sample_chunks(5)
        calls = []

        def fake_generate(question, context, correction_feedback=None):
            calls.append(correction_feedback)
            return "Fact A [1]. Fact B [2]. Fact C [4]."

        engine._generate = fake_generate
        engine._evaluate_groundedness = _supported_judge

        result = engine.answer("How does the Transformer work?")

        self.assertEqual(len(calls), 1)
        self.assertEqual(result["regeneration_attempts"], 0)
        self.assertEqual(result["verification_status"], "judge_passed")
        self.assertTrue(result["citation_validation"]["valid"])
        self.assertEqual(
            [c["source_index"] for c in result["cited_sources"]], [1, 2, 4]
        )
        self.assertEqual(
            [c["chunk_id"] for c in result["cited_sources"]],
            ["chunk_1", "chunk_2", "chunk_4"],
        )
        self.assertEqual(
            [c["page"] for c in result["cited_sources"]], [1, 2, 4]
        )
        # Backward compatibility: citations keeps all 5 retrieved with cited flags.
        self.assertEqual(len(result["citations"]), 5)
        self.assertEqual(
            [c["cited"] for c in result["citations"]],
            [True, True, False, True, False],
        )

    def test_regeneration_updates_cited_sources_to_final_answer(self):
        engine = RAGEngine.__new__(RAGEngine)
        engine.retrieve = lambda question, top_k=5, candidate_k=15: _sample_chunks(3)
        answers = iter(
            [
                "Unsupported marker [99].",
                "Corrected grounded claim [Source 2].",
            ]
        )
        engine._generate = lambda question, context, correction_feedback=None: next(
            answers
        )
        engine._evaluate_groundedness = _supported_judge

        result = engine.answer("Explain positional encoding.")

        self.assertEqual(result["regeneration_attempts"], 1)
        self.assertEqual(result["verification_status"], "judge_passed")
        self.assertTrue(result["citation_validation"]["valid"])
        self.assertEqual(result["citation_validation"]["referenced_sources"], [2])
        self.assertEqual(
            [c["source_index"] for c in result["cited_sources"]], [2]
        )
        self.assertEqual(result["cited_sources"][0]["chunk_id"], "chunk_2")
        self.assertEqual(
            [c["cited"] for c in result["citations"]], [False, True, False]
        )

    def test_groundedness_maps_chunks_by_position_even_without_chunk_ids(self):
        engine = RAGEngine.__new__(RAGEngine)
        chunks = [
            {"text": "First chunk text", "source": "doc.pdf", "page": 1},
            {"text": "Second chunk text", "source": "doc.pdf", "page": 2},
        ]
        captured = {}

        def fake_create(**kwargs):
            captured["prompt"] = kwargs["messages"][1]["content"]

            class Msg:
                content = (
                    '{"claims": [{"claim": "c", "citations": [2], '
                    '"verdict": "supported", "reason": "ok"}], '
                    '"overall": "supported", "summary": "ok"}'
                )

            class Choice:
                message = Msg()

            class Resp:
                choices = [Choice()]

            return Resp()

        class FakeCompletions:
            create = staticmethod(fake_create)

        class FakeChat:
            completions = FakeCompletions()

        class FakeClient:
            chat = FakeChat()

        engine.client = FakeClient()
        citations = [
            {"source_index": 1, "source": "doc.pdf", "page": 1, "chunk_id": None},
            {"source_index": 2, "source": "doc.pdf", "page": 2, "chunk_id": None},
        ]

        engine._evaluate_groundedness("Claim [2]", citations, chunks)
        self.assertIn('"1": {"citation": {"source_index": 1', captured["prompt"])
        self.assertIn('"text": ["First chunk text"]', captured["prompt"])
        self.assertIn('"text": ["Second chunk text"]', captured["prompt"])

    def test_repeated_markers_and_exact_page_metadata_preserved(self):
        engine = RAGEngine.__new__(RAGEngine)
        chunks = [
            {
                "text": "Attention math.",
                "source": "1706.03762v7.pdf",
                "page": 4,
                "chunk_id": "chunk_9",
                "reranker_score": 5.5,
            },
            {
                "text": "Label smoothing hurts perplexity.",
                "source": "1706.03762v7.pdf",
                "page": 8,
                "chunk_id": "chunk_24",
                "reranker_score": 3.2,
            },
        ]
        engine.retrieve = lambda question, top_k=5, candidate_k=15: chunks
        engine._generate = (
            lambda question, context, correction_feedback=None: (
                "Math [Source 1] repeated [1] and again [Source 1]."
            )
        )
        engine._evaluate_groundedness = _supported_judge

        result = engine.answer("Explain attention math.")
        self.assertEqual(result["citation_validation"]["referenced_sources"], [1])
        self.assertEqual(len(result["cited_sources"]), 1)
        self.assertEqual(result["cited_sources"][0]["page"], 4)
        self.assertEqual(result["cited_sources"][0]["chunk_id"], "chunk_9")
        self.assertEqual(result["citation_validation"]["unused_sources"], [2])

    def test_api_derives_cited_sources_when_missing_from_legacy_engine_result(self):
        previous = getattr(main_module.app.state, "rag_engine", None)

        class LegacyEngine:
            def answer(self, question):
                return {
                    "answer": "Answer citing [1] and [4].",
                    "citations": [
                        {"source_index": i, "source": "paper.pdf", "page": i, "chunk_id": f"c{i}"}
                        for i in range(1, 6)
                    ],
                    "retrieved_chunks": _sample_chunks(5),
                    "citation_validation": {
                        "valid": True,
                        "referenced_sources": [1, 4],
                        "invalid_sources": [],
                        "has_citations": True,
                    },
                    "verification_status": "judge_passed",
                    "regeneration_attempts": 0,
                }

        main_module.app.state.rag_engine = LegacyEngine()
        try:
            client = TestClient(main_module.app)
            resp = client.post("/ask", json={"question": "Test citation mapping?"})
            self.assertEqual(resp.status_code, 200)
            body = resp.json()
            self.assertEqual(
                [c["source_index"] for c in body["cited_sources"]], [1, 4]
            )
            self.assertEqual(len(body["citations"]), 5)
            self.assertEqual(
                [c["cited"] for c in body["citations"]],
                [True, False, False, True, False],
            )
        finally:
            main_module.app.state.rag_engine = previous


if __name__ == "__main__":
    unittest.main()
