import unittest

import httpx
from groq import AuthenticationError, RateLimitError

from app.generation.answer import call_with_bounded_backoff, validate_citations


class TestBibliographyParsing(unittest.TestCase):
    def test_explicit_source_marker_always_validates(self):
        res = validate_citations("Transformer uses attention [Source 1].", 5)
        self.assertTrue(res["valid"])
        self.assertEqual(res["valid_sources"], [1])
        self.assertEqual(res["bibliography_references"], [])

    def test_compact_numeric_source_marker_validates(self):
        res = validate_citations("Attention enables parallelization [1].", 5)
        self.assertTrue(res["valid"])
        self.assertEqual(res["valid_sources"], [1])
        self.assertEqual(res["invalid_sources"], [])

    def test_ignores_paper_bibliography_reference_present_in_source_text(self):
        source_texts = ["We employed label smoothing of value 0.1 [36]."]
        res = validate_citations(
            "Label smoothing [36] hurts perplexity [Source 1].",
            5,
            source_texts=source_texts,
        )
        self.assertTrue(res["valid"])
        self.assertEqual(res["valid_sources"], [1])
        self.assertEqual(res["invalid_sources"], [])
        self.assertEqual(res["bibliography_references"], [36])

    def test_ignores_references_list_with_cue_words(self):
        res = validate_citations(
            "References [36] and [42] discuss regularization [Source 2].",
            5,
        )
        self.assertTrue(res["valid"])
        self.assertEqual(res["valid_sources"], [2])
        self.assertEqual(res["invalid_sources"], [])
        self.assertEqual(res["bibliography_references"], [36, 42])

    def test_mixed_bibliography_and_multiple_valid_sources(self):
        source_texts = [
            "BerkeleyParser [29] and RNN models [37] were compared.",
            "Adam optimizer [20] was used.",
        ]
        answer = (
            "The model outperformed BerkeleyParser [29] and RNNs [37] "
            "using Adam [20] [Source 1, Source 2]."
        )
        res = validate_citations(answer, 5, source_texts=source_texts)
        self.assertTrue(res["valid"])
        self.assertEqual(res["valid_sources"], [1, 2])
        self.assertEqual(res["invalid_sources"], [])
        self.assertEqual(res["bibliography_references"], [20, 29, 37])

    def test_never_ignores_unknown_source_or_explicit_invalid_source(self):
        res_unknown = validate_citations("Fabricated claim [99].", 5)
        self.assertFalse(res_unknown["valid"])
        self.assertEqual(res_unknown["invalid_sources"], [99])

        res_explicit = validate_citations(
            "Explicit bad marker [Source 36].",
            5,
            source_texts=["Label smoothing [36]."],
        )
        self.assertFalse(res_explicit["valid"])
        self.assertEqual(res_explicit["invalid_sources"], [36])


class TestGroqRateLimitBackoff(unittest.TestCase):
    def _rate_limit(self, retry_after=None):
        headers = {"retry-after": str(retry_after)} if retry_after is not None else {}
        req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
        resp = httpx.Response(429, headers=headers, request=req)
        return RateLimitError("rate limited", response=resp, body=None)

    def test_retries_once_respecting_short_retry_after(self):
        sleeps = []
        calls = 0

        def flaky():
            nonlocal calls
            calls += 1
            if calls == 1:
                raise self._rate_limit(retry_after=1.5)
            return "ok"

        result = call_with_bounded_backoff(
            flaky, max_retries=1, max_wait_seconds=5.0, sleep_fn=sleeps.append
        )
        self.assertEqual(result, "ok")
        self.assertEqual(calls, 2)
        self.assertEqual(sleeps, [1.5])

    def test_fails_fast_when_retry_after_exceeds_max_wait(self):
        sleeps = []
        calls = 0

        def slow_limit():
            nonlocal calls
            calls += 1
            raise self._rate_limit(retry_after=30)

        with self.assertRaises(RateLimitError):
            call_with_bounded_backoff(
                slow_limit, max_retries=2, max_wait_seconds=5.0, sleep_fn=sleeps.append
            )
        self.assertEqual(calls, 1)
        self.assertEqual(sleeps, [])

    def test_exponential_backoff_with_jitter_when_header_missing(self):
        sleeps = []
        calls = 0

        def always_limited():
            nonlocal calls
            calls += 1
            raise self._rate_limit()

        with self.assertRaises(RateLimitError):
            call_with_bounded_backoff(
                always_limited,
                max_retries=2,
                max_wait_seconds=10.0,
                base_delay=1.0,
                sleep_fn=sleeps.append,
                jitter_fn=lambda a, b: 0.1,
            )
        self.assertEqual(calls, 3)
        self.assertEqual(sleeps, [1.1, 2.1])

    def test_never_retries_authentication_error(self):
        calls = 0
        req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
        err = AuthenticationError(
            "bad key", response=httpx.Response(401, request=req), body=None
        )

        def fail_auth():
            nonlocal calls
            calls += 1
            raise err

        with self.assertRaises(AuthenticationError):
            call_with_bounded_backoff(fail_auth, max_retries=2, sleep_fn=lambda _: None)
        self.assertEqual(calls, 1)


if __name__ == "__main__":
    unittest.main()
