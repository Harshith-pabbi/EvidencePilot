const DEFAULT_API_URL = "http://127.0.0.1:8000";
export const DEFAULT_TIMEOUT_MS = 60000;

export function resolveApiBaseUrl(overrideUrl) {
  const envUrl =
    typeof import.meta !== "undefined" && import.meta.env
      ? import.meta.env.VITE_API_URL
      : undefined;
  const raw = overrideUrl ?? envUrl ?? DEFAULT_API_URL;
  return String(raw).trim().replace(/\/+$/, "") || DEFAULT_API_URL;
}

export const API_BASE_URL = resolveApiBaseUrl();

export class ApiError extends Error {
  constructor(message, { code = "UNKNOWN_ERROR", status = null } = {}) {
    super(message);
    this.name = "ApiError";
    this.code = code;
    this.status = status;
  }
}

function extractErrorDetail(payload) {
  if (!payload || typeof payload !== "object") {
    return null;
  }
  if (typeof payload.detail === "string" && payload.detail.trim()) {
    return payload.detail.trim();
  }
  if (Array.isArray(payload.detail) && payload.detail.length > 0) {
    const first = payload.detail[0];
    if (first && typeof first.msg === "string") {
      return first.msg.replace(/^Value error,\s*/i, "");
    }
  }
  return null;
}

function normalizeAskResponse(payload) {
  if (!payload || typeof payload !== "object" || Array.isArray(payload)) {
    throw new ApiError("Received a malformed response from the backend API.", {
      code: "MALFORMED_RESPONSE",
    });
  }

  if (typeof payload.answer !== "string" || !payload.answer.trim()) {
    throw new ApiError(
      "The backend returned an empty answer. Please try again.",
      { code: "EMPTY_ANSWER" }
    );
  }

  return {
    answer: payload.answer,
    citations: Array.isArray(payload.citations) ? payload.citations : [],
    cited_sources: Array.isArray(payload.cited_sources)
      ? payload.cited_sources
      : [],
    retrieved_chunks: Array.isArray(payload.retrieved_chunks)
      ? payload.retrieved_chunks
      : [],
    citation_validation:
      payload.citation_validation &&
      typeof payload.citation_validation === "object"
        ? payload.citation_validation
        : null,
    groundedness:
      payload.groundedness && typeof payload.groundedness === "object"
        ? payload.groundedness
        : null,
    verification_status:
      typeof payload.verification_status === "string"
        ? payload.verification_status
        : null,
    regeneration_attempts:
      typeof payload.regeneration_attempts === "number" &&
      Number.isFinite(payload.regeneration_attempts)
        ? payload.regeneration_attempts
        : 0,
    relevance:
      payload.relevance && typeof payload.relevance === "object"
        ? payload.relevance
        : null,
  };
}

export async function checkHealth({
  baseUrl = API_BASE_URL,
  timeoutMs = 5000,
  fetchImpl = globalThis.fetch,
} = {}) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);

  try {
    const response = await fetchImpl(`${resolveApiBaseUrl(baseUrl)}/health`, {
      method: "GET",
      signal: controller.signal,
    });
    if (!response.ok) {
      return { ok: false, engineReady: false };
    }
    const data = await response.json();
    return {
      ok: data?.status === "healthy",
      engineReady: Boolean(data?.engine_ready),
    };
  } catch {
    return { ok: false, engineReady: false };
  } finally {
    clearTimeout(timer);
  }
}

export async function askQuestion(
  question,
  {
    baseUrl = API_BASE_URL,
    timeoutMs = DEFAULT_TIMEOUT_MS,
    fetchImpl = globalThis.fetch,
  } = {}
) {
  const cleaned = typeof question === "string" ? question.trim() : "";

  if (!cleaned) {
    throw new ApiError("Please enter a question before submitting.", {
      code: "VALIDATION",
    });
  }

  if (cleaned.length < 3) {
    throw new ApiError("Please enter at least 3 characters.", {
      code: "VALIDATION",
    });
  }

  if (cleaned.length > 2000) {
    throw new ApiError("Question must be 2000 characters or fewer.", {
      code: "VALIDATION",
    });
  }

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);

  let response;
  try {
    response = await fetchImpl(`${resolveApiBaseUrl(baseUrl)}/ask`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ question: cleaned }),
      signal: controller.signal,
    });
  } catch (err) {
    if (err && err.name === "AbortError") {
      throw new ApiError(
        "The request timed out while waiting for the backend. Please try again.",
        { code: "TIMEOUT" }
      );
    }
    throw new ApiError(
      "Unable to reach the EvidencePilot backend. Make sure the API server is running.",
      { code: "NETWORK" }
    );
  } finally {
    clearTimeout(timer);
  }

  let payload;
  try {
    payload = await response.json();
  } catch {
    if (!response.ok) {
      throw new ApiError(
        `Backend request failed with HTTP ${response.status}.`,
        { code: `HTTP_${response.status}`, status: response.status }
      );
    }
    throw new ApiError("Received invalid JSON from the backend API.", {
      code: "MALFORMED_RESPONSE",
      status: response.status,
    });
  }

  if (!response.ok) {
    const detail = extractErrorDetail(payload);
    if (response.status === 400) {
      throw new ApiError(
        detail || "The request was rejected as invalid (HTTP 400).",
        { code: "HTTP_400", status: 400 }
      );
    }
    if (response.status === 422) {
      throw new ApiError(
        detail || "Please check your question and try again (HTTP 422).",
        { code: "HTTP_422", status: 422 }
      );
    }
    if (response.status === 429) {
      throw new ApiError(
        detail || "Too many requests right now. Please try again shortly.",
        { code: "HTTP_429", status: 429 }
      );
    }
    if (response.status === 502) {
      throw new ApiError(
        detail || "The LLM provider rejected authentication (HTTP 502).",
        { code: "HTTP_502", status: 502 }
      );
    }
    if (response.status === 504) {
      throw new ApiError(
        detail || "The LLM provider timed out (HTTP 504). Please try again.",
        { code: "HTTP_504", status: 504 }
      );
    }
    if (response.status === 503) {
      throw new ApiError(
        detail || "The RAG engine is not ready yet. Please try again shortly.",
        { code: "HTTP_503", status: 503 }
      );
    }
    if (response.status >= 500) {
      throw new ApiError(
        detail || "The backend encountered an internal error (HTTP 500).",
        { code: "HTTP_500", status: response.status }
      );
    }
    throw new ApiError(
      detail || `Unexpected API error (HTTP ${response.status}).`,
      { code: "HTTP_ERROR", status: response.status }
    );
  }

  return normalizeAskResponse(payload);
}

export async function listDocuments({
  baseUrl = API_BASE_URL,
  timeoutMs = 15000,
  fetchImpl = globalThis.fetch,
} = {}) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const response = await fetchImpl(`${resolveApiBaseUrl(baseUrl)}/documents`, {
      method: "GET",
      signal: controller.signal,
    });
    const payload = await response.json();
    if (!response.ok) {
      throw new ApiError(
        extractErrorDetail(payload) ||
          `Failed to load documents (HTTP ${response.status}).`,
        { code: `HTTP_${response.status}`, status: response.status }
      );
    }
    return Array.isArray(payload?.documents) ? payload.documents : [];
  } catch (err) {
    if (err instanceof ApiError) throw err;
    if (err && err.name === "AbortError") {
      throw new ApiError("Timed out loading indexed documents.", {
        code: "TIMEOUT",
      });
    }
    throw new ApiError(
      "Unable to reach the EvidencePilot backend. Make sure the API server is running.",
      { code: "NETWORK" }
    );
  } finally {
    clearTimeout(timer);
  }
}

export async function uploadDocument(
  file,
  {
    baseUrl = API_BASE_URL,
    timeoutMs = 120000,
    fetchImpl = globalThis.fetch,
  } = {}
) {
  if (!file) {
    throw new ApiError("Please select a PDF file to upload.", {
      code: "VALIDATION",
    });
  }
  const name = typeof file.name === "string" ? file.name.toLowerCase() : "";
  if (!name.endsWith(".pdf")) {
    throw new ApiError("Only PDF (.pdf) files are supported.", {
      code: "VALIDATION",
    });
  }

  const formData = new FormData();
  formData.append("file", file);

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const response = await fetchImpl(
      `${resolveApiBaseUrl(baseUrl)}/documents/upload`,
      {
        method: "POST",
        body: formData,
        signal: controller.signal,
      }
    );
    const payload = await response.json();
    if (!response.ok) {
      throw new ApiError(
        extractErrorDetail(payload) ||
          `Upload failed (HTTP ${response.status}).`,
        { code: `HTTP_${response.status}`, status: response.status }
      );
    }
    return payload;
  } catch (err) {
    if (err instanceof ApiError) throw err;
    if (err && err.name === "AbortError") {
      throw new ApiError("Document upload timed out. Please try again.", {
        code: "TIMEOUT",
      });
    }
    throw new ApiError("Unable to upload document right now.", {
      code: "NETWORK",
    });
  } finally {
    clearTimeout(timer);
  }
}

export async function deleteDocument(
  documentId,
  {
    baseUrl = API_BASE_URL,
    timeoutMs = 30000,
    fetchImpl = globalThis.fetch,
  } = {}
) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const response = await fetchImpl(
      `${resolveApiBaseUrl(baseUrl)}/documents/${encodeURIComponent(documentId)}`,
      {
        method: "DELETE",
        signal: controller.signal,
      }
    );
    const payload = await response.json();
    if (!response.ok) {
      throw new ApiError(
        extractErrorDetail(payload) ||
          `Delete failed (HTTP ${response.status}).`,
        { code: `HTTP_${response.status}`, status: response.status }
      );
    }
    return payload;
  } catch (err) {
    if (err instanceof ApiError) throw err;
    if (err && err.name === "AbortError") {
      throw new ApiError("Document deletion timed out.", { code: "TIMEOUT" });
    }
    throw new ApiError("Unable to delete document right now.", {
      code: "NETWORK",
    });
  } finally {
    clearTimeout(timer);
  }
}
