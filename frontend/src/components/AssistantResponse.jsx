import { useState } from "react";
import {
  AlertTriangle,
  BrainCircuit,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  FileText,
  ShieldAlert,
  ShieldCheck,
} from "lucide-react";

const STATUS_META = {
  judge_passed: {
    label: "Verified Grounded",
    tone: "success",
    Icon: CheckCircle2,
  },
  deterministic_safeguard_applied: {
    label: "Safeguard Applied",
    tone: "warning",
    Icon: ShieldCheck,
  },
  grounded_abstention: {
    label: "Grounded Abstention",
    tone: "neutral",
    Icon: ShieldAlert,
  },
  insufficient_relevance: {
    label: "Abstained · Low Relevance",
    tone: "warning",
    Icon: ShieldAlert,
  },
  no_evidence: {
    label: "Abstained · No Evidence",
    tone: "warning",
    Icon: ShieldAlert,
  },
  invalid_relevance_scores: {
    label: "Abstained · Unverifiable Scores",
    tone: "danger",
    Icon: AlertTriangle,
  },
  retrieval_failure: {
    label: "Retrieval Error",
    tone: "danger",
    Icon: AlertTriangle,
  },
  judge_failed: {
    label: "Unverified Claims",
    tone: "danger",
    Icon: AlertTriangle,
  },
  citation_failure: {
    label: "Citation Issue",
    tone: "danger",
    Icon: AlertTriangle,
  },
};

function formatScore(value) {
  return typeof value === "number" && Number.isFinite(value)
    ? value.toFixed(2)
    : "N/A";
}

export default function AssistantResponse({ data }) {
  const [showEvidence, setShowEvidence] = useState(false);

  const statusKey = data.verification_status || "unknown";
  const meta = STATUS_META[statusKey] || {
    label: data.verification_status || "Status unavailable",
    tone: "neutral",
    Icon: ShieldAlert,
  };
  const StatusIcon = meta.Icon;

  const citations = data.citations || [];
  const chunks = data.retrieved_chunks || [];
  const validation = data.citation_validation;
  const groundedness = data.groundedness;
  const relevance = data.relevance;

  return (
    <div className="message-row assistant">
      <div className="assistant-avatar" aria-hidden="true">
        <BrainCircuit size={20} />
      </div>

      <div className="assistant-message response-card">
        <div className="response-meta">
          <span className={`verify-badge ${meta.tone}`}>
            <StatusIcon size={13} />
            {meta.label}
          </span>

          {data.regeneration_attempts > 0 && (
            <span className="meta-pill">
              Corrected ({data.regeneration_attempts} retry)
            </span>
          )}

          {relevance?.partial_evidence && (
            <span className="meta-pill warning">Partial evidence</span>
          )}
        </div>

        <p className="answer-text">{data.answer}</p>

        {(groundedness || relevance || validation) && (
          <div className="verification-details">
            {groundedness && (
              <div className="verification-item">
                <strong>Groundedness:</strong>{" "}
                <span>
                  {groundedness.overall || "unknown"}
                  {typeof groundedness.supported_claim_count === "number" &&
                  typeof groundedness.claim_count === "number"
                    ? ` (${groundedness.supported_claim_count}/${groundedness.claim_count} claims supported)`
                    : ""}
                </span>
                {groundedness.summary && (
                  <small className="verification-summary">
                    {groundedness.summary}
                  </small>
                )}
              </div>
            )}

            {relevance && (
              <div className="verification-item">
                <strong>Relevance gate:</strong>{" "}
                <span>
                  {relevance.decision}
                  {typeof relevance.max_score === "number"
                    ? ` · max score ${formatScore(relevance.max_score)}`
                    : ""}
                  {typeof relevance.threshold === "number"
                    ? ` (threshold ${formatScore(relevance.threshold)})`
                    : ""}
                </span>
              </div>
            )}

            {validation && (
              <div className="verification-item">
                <strong>Citations:</strong>{" "}
                <span>
                  {validation.valid
                    ? `Valid (${(validation.referenced_sources || []).length} referenced)`
                    : validation.has_citations
                      ? `Invalid source references: ${(validation.invalid_sources || []).join(", ")}`
                      : "None cited"}
                </span>
              </div>
            )}
          </div>
        )}

        <div className="citations-section">
          <div className="section-mini-label">
            <FileText size={13} />
            Citations ({citations.length})
          </div>
          {citations.length > 0 ? (
            <ul className="citations-list">
              {citations.map((citation, idx) => (
                <li
                  key={`${citation.chunk_id || "c"}-${citation.source_index ?? idx}`}
                  className="citation-item"
                >
                  <span className="citation-index">
                    Source {citation.source_index ?? idx + 1}
                  </span>
                  <span className="citation-source">
                    {typeof citation.source === "string"
                      ? citation.source
                      : "Indexed document"}
                    {citation.page != null ? ` · Page ${citation.page}` : ""}
                    {citation.chunk_id ? ` · ${citation.chunk_id}` : ""}
                  </span>
                </li>
              ))}
            </ul>
          ) : (
            <p className="empty-inline-note">
              No citations were returned for this response.
            </p>
          )}
        </div>

        {chunks.length > 0 && (
          <div className="evidence-section">
            <button
              type="button"
              className="evidence-toggle"
              onClick={() => setShowEvidence((prev) => !prev)}
              aria-expanded={showEvidence}
            >
              <span>
                Retrieved evidence ({chunks.length}{" "}
                {chunks.length === 1 ? "passage" : "passages"})
              </span>
              {showEvidence ? (
                <ChevronUp size={15} />
              ) : (
                <ChevronDown size={15} />
              )}
            </button>

            {showEvidence && (
              <div className="evidence-list">
                {chunks.map((chunk, idx) => (
                  <article
                    className="evidence-card"
                    key={`${chunk.chunk_id || "chunk"}-${idx}`}
                  >
                    <div className="evidence-header">
                      <span>
                        <strong>
                          {typeof chunk.source === "string"
                            ? chunk.source
                            : "Document"}
                        </strong>
                        {chunk.page != null ? ` · p. ${chunk.page}` : ""}
                        {chunk.chunk_id ? ` · ${chunk.chunk_id}` : ""}
                      </span>
                      <span className="evidence-score">
                        Reranker: {formatScore(chunk.reranker_score)}
                      </span>
                    </div>
                    <p className="evidence-text">
                      {chunk.text || "No passage text available."}
                    </p>
                  </article>
                ))}
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
