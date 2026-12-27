import assert from "node:assert/strict";
import test from "node:test";
import { ApiError, askQuestion, checkHealth } from "./client.js";

test("rejects empty, whitespace, and too-short questions without fetching", async () => {
  let called = false;
  const fakeFetch = async () => {
    called = true;
    throw new Error("should not be called");
  };

  for (const input of ["", "   ", "ab"]) {
    await assert.rejects(
      () => askQuestion(input, { fetchImpl: fakeFetch }),
      (err) => err instanceof ApiError && err.code === "VALIDATION"
    );
  }
  assert.equal(called, false);
});

test("returns normalized answer with citations and verification metadata", async () => {
  const fakeFetch = async (url, init) => {
    assert.equal(url, "http://api.test/ask");
    assert.equal(init.method, "POST");
    assert.deepEqual(JSON.parse(init.body), {
      question: "What is self-attention?",
    });
    return {
      ok: true,
      status: 200,
      async json() {
        return {
          answer: "Self-attention relates positions in a sequence [Source 1].",
          citations: [{ source_index: 1, source: "paper.pdf", page: 2 }],
          retrieved_chunks: [{ chunk_id: "c1", text: "evidence" }],
          citation_validation: { valid: true, has_citations: true },
          groundedness: { overall: "supported" },
          verification_status: "judge_passed",
          regeneration_attempts: 1,
          relevance: { decision: "continue", max_score: 4.1 },
        };
      },
    };
  };

  const result = await askQuestion("  What is self-attention?  ", {
    baseUrl: "http://api.test/",
    fetchImpl: fakeFetch,
  });

  assert.equal(result.verification_status, "judge_passed");
  assert.equal(result.regeneration_attempts, 1);
  assert.equal(result.citations.length, 1);
  assert.equal(result.retrieved_chunks.length, 1);
});

test("handles missing optional fields safely", async () => {
  const fakeFetch = async () => ({
    ok: true,
    status: 200,
    async json() {
      return { answer: "Grounded answer without optional metadata." };
    },
  });

  const result = await askQuestion("Valid question?", { fetchImpl: fakeFetch });
  assert.deepEqual(result.citations, []);
  assert.deepEqual(result.retrieved_chunks, []);
  assert.equal(result.citation_validation, null);
  assert.equal(result.groundedness, null);
  assert.equal(result.verification_status, null);
  assert.equal(result.regeneration_attempts, 0);
  assert.equal(result.relevance, null);
});

test("maps HTTP 400, 422, 500, and 503 errors explicitly", async () => {
  const cases = [
    [400, { detail: "Bad query" }, "HTTP_400", "Bad query"],
    [
      422,
      { detail: [{ msg: "Value error, Question too short" }] },
      "HTTP_422",
      "Question too short",
    ],
    [500, { detail: "Server error" }, "HTTP_500", "Server error"],
    [503, { detail: "Engine starting" }, "HTTP_503", "Engine starting"],
  ];

  for (const [status, body, expectedCode, expectedMsg] of cases) {
    const fakeFetch = async () => ({
      ok: false,
      status,
      async json() {
        return body;
      },
    });
    await assert.rejects(
      () => askQuestion("Valid question?", { fetchImpl: fakeFetch }),
      (err) =>
        err instanceof ApiError &&
        err.code === expectedCode &&
        err.status === status &&
        err.message.includes(expectedMsg)
    );
  }
});

test("handles network failure, timeout, malformed JSON, and empty answer", async () => {
  await assert.rejects(
    () =>
      askQuestion("Valid question?", {
        fetchImpl: async () => {
          throw new TypeError("Failed to fetch");
        },
      }),
    (err) => err instanceof ApiError && err.code === "NETWORK"
  );

  await assert.rejects(
    () =>
      askQuestion("Valid question?", {
        timeoutMs: 20,
        fetchImpl: async (_url, { signal }) =>
          new Promise((_resolve, reject) => {
            signal.addEventListener("abort", () => {
              const abortErr = new Error("Aborted");
              abortErr.name = "AbortError";
              reject(abortErr);
            });
          }),
      }),
    (err) => err instanceof ApiError && err.code === "TIMEOUT"
  );

  await assert.rejects(
    () =>
      askQuestion("Valid question?", {
        fetchImpl: async () => ({
          ok: true,
          status: 200,
          async json() {
            throw new SyntaxError("Unexpected token");
          },
        }),
      }),
    (err) => err instanceof ApiError && err.code === "MALFORMED_RESPONSE"
  );

  await assert.rejects(
    () =>
      askQuestion("Valid question?", {
        fetchImpl: async () => ({
          ok: true,
          status: 200,
          async json() {
            return { answer: "   " };
          },
        }),
      }),
    (err) => err instanceof ApiError && err.code === "EMPTY_ANSWER"
  );
});

test("checkHealth reports healthy and offline states", async () => {
  const healthy = await checkHealth({
    fetchImpl: async () => ({
      ok: true,
      async json() {
        return { status: "healthy", engine_ready: true };
      },
    }),
  });
  assert.deepEqual(healthy, { ok: true, engineReady: true });

  const offline = await checkHealth({
    fetchImpl: async () => {
      throw new Error("ECONNREFUSED");
    },
  });
  assert.deepEqual(offline, { ok: false, engineReady: false });
});
