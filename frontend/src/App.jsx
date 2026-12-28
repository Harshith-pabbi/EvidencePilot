import { useEffect, useRef, useState } from "react";
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  BrainCircuit,
  ExternalLink,
  FileText,
  Loader2,
  RotateCcw,
  Search,
  ShieldCheck,
  Sparkles,
} from "lucide-react";
import { API_BASE_URL, askQuestion, checkHealth } from "./api/client";
import AssistantResponse from "./components/AssistantResponse";
import DocumentManager from "./components/DocumentManager";
import "./App.css";

const SAMPLE_QUESTIONS = [
  "What is the Transformer architecture?",
  "How does multi-head attention work?",
  "Why does the Transformer use positional encoding?",
  "What is the current population of Hyderabad in 2026?",
];

let nextMessageId = 1;
function createMessageId() {
  return `msg-${nextMessageId++}`;
}

function App() {
  const [query, setQuery] = useState("");
  const [activeTab, setActiveTab] = useState("chat"); // "chat" | "corpus"
  const [messages, setMessages] = useState([]);
  const [isLoading, setIsLoading] = useState(false);
  const [validationError, setValidationError] = useState("");
  const [apiStatus, setApiStatus] = useState("checking"); // "checking" | "online" | "offline"
  const inFlightRef = useRef(false);
  const endRef = useRef(null);

  useEffect(() => {
    let active = true;
    checkHealth().then((status) => {
      if (!active) return;
      setApiStatus(status.ok && status.engineReady ? "online" : "offline");
    });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    if (messages.length > 0 || isLoading) {
      endRef.current?.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  }, [messages, isLoading]);

  async function submitQuestion(rawQuestion) {
    if (inFlightRef.current) {
      return;
    }

    const cleaned = (rawQuestion ?? query).trim();
    if (!cleaned) {
      setValidationError("Please enter a question before submitting.");
      return;
    }
    if (cleaned.length < 3) {
      setValidationError("Please enter at least 3 characters.");
      return;
    }

    setValidationError("");
    setQuery("");
    setIsLoading(true);
    inFlightRef.current = true;

    const userMsgId = createMessageId();
    setMessages((prev) => [
      ...prev,
      { id: userMsgId, role: "user", question: cleaned },
    ]);

    try {
      const data = await askQuestion(cleaned);
      setApiStatus("online");
      setMessages((prev) => [
        ...prev,
        { id: createMessageId(), role: "assistant", data },
      ]);
    } catch (err) {
      if (err?.code === "NETWORK" || err?.code === "HTTP_503") {
        setApiStatus("offline");
      }
      setMessages((prev) => [
        ...prev,
        {
          id: createMessageId(),
          role: "error",
          question: cleaned,
          error:
            err?.message || "Something went wrong while processing your request.",
          code: err?.code || "ERROR",
        },
      ]);
    } finally {
      inFlightRef.current = false;
      setIsLoading(false);
    }
  }

  function handleSubmit(e) {
    e.preventDefault();
    submitQuestion(query);
  }

  function handleClear() {
    if (isLoading) return;
    setMessages([]);
    setValidationError("");
  }

  const statusLabel =
    apiStatus === "online"
      ? "API Connected"
      : apiStatus === "offline"
        ? "API Unavailable"
        : "Checking API...";

  return (
    <div className="app">
      <nav className="navbar">
        <div className="brand">
          <div className="brand-icon">
            <BrainCircuit size={22} />
          </div>
          Evidence<span>Pilot</span>
        </div>

        <div className="nav-links">
          <a href="#features">Features</a>
          <a href="#workflow">How it works</a>
          <a href="#evaluation">Evaluation</a>
        </div>

        <a className="nav-button" href="#demo">
          Open Workspace <ArrowRight size={16} />
        </a>
      </nav>

      <main>
        <section className="hero">
          <div className="hero-badge">
            <Sparkles size={14} /> Grounded AI Research Assistant
          </div>

          <h1>
            Research with evidence.
            <br />
            <span>Not hallucinations.</span>
          </h1>

          <p className="hero-description">
            EvidencePilot transforms research documents into trustworthy,
            evidence-grounded answers with intelligent retrieval, relevance
            filtering, and source citations.
          </p>

          <div className="hero-actions">
            <a href="#demo" className="primary-button">
              Ask a Question <ArrowRight size={18} />
            </a>
            <a
              href="https://github.com/Harshith-pabbi/EvidencePilot"
              target="_blank"
              rel="noreferrer"
              className="secondary-button"
            >
              <ExternalLink size={18} /> GitHub
            </a>
          </div>

          <div className="hero-trust">
            <span>
              <ShieldCheck size={16} /> Fail-closed relevance gate
            </span>
            <span>
              <Activity size={16} /> Groundedness verification
            </span>
            <span>
              <FileText size={16} /> Source-cited answers
            </span>
          </div>
        </section>

        <section className="demo-section" id="demo">
          <div className="demo-window">
            <div className="window-header">
              <div className="window-dots">
                <i />
                <i />
                <i />
              </div>
              <span>EvidencePilot Workspace</span>
              <span className={`status ${apiStatus}`}>
                <span /> {statusLabel}
              </span>
            </div>

            <div className="workspace">
              <aside className="sidebar">
                <div className="side-label">WORKSPACE</div>
                <button
                  type="button"
                  className={`side-item side-button ${activeTab === "chat" ? "active" : ""}`}
                  onClick={() => setActiveTab("chat")}
                >
                  <Search size={17} /> Research Assistant
                </button>
                <button
                  type="button"
                  className={`side-item side-button ${activeTab === "corpus" ? "active" : ""}`}
                  onClick={() => setActiveTab("corpus")}
                >
                  <FileText size={17} /> Indexed Corpus
                </button>
                <div className="side-item">
                  <Activity size={17} /> Grounding Checks
                </div>

                <div className="sidebar-bottom">
                  <ShieldCheck size={17} />
                  <div>
                    <strong>Grounding enabled</strong>
                    <small>Fail-closed relevance gate</small>
                  </div>
                </div>
              </aside>

              <div className="chat-area">
                <div className="chat-heading">
                  <div>
                    <h3>
                      {activeTab === "chat"
                        ? "Research Assistant"
                        : "Indexed Corpus"}
                    </h3>
                    <p>
                      {activeTab === "chat"
                        ? `Ask questions against your indexed documents (${API_BASE_URL}).`
                        : "Upload, inspect, or remove PDF documents in the search index."}
                    </p>
                  </div>
                  <div className="chat-heading-actions">
                    {activeTab === "chat" && messages.length > 0 && (
                      <button
                        type="button"
                        className="clear-button"
                        onClick={handleClear}
                        disabled={isLoading}
                      >
                        <RotateCcw size={13} /> Clear
                      </button>
                    )}
                    <span className={`online ${apiStatus}`}>
                      ● {apiStatus === "online" ? "Ready" : statusLabel}
                    </span>
                  </div>
                </div>

                {activeTab === "corpus" ? (
                  <DocumentManager />
                ) : (
                  <>
                <div className="chat-content" aria-live="polite">
                  {messages.length === 0 ? (
                    <div className="message-row assistant">
                      <div className="assistant-avatar" aria-hidden="true">
                        <BrainCircuit size={20} />
                      </div>
                      <div className="assistant-message">
                        <strong>Ask your indexed knowledge base</strong>
                        <p>
                          Submit a research question to retrieve ranked
                          passages, run the relevance gate, generate a cited
                          answer, and verify groundedness. Unsupported queries
                          abstain safely.
                        </p>
                        <div className="sample-questions">
                          {SAMPLE_QUESTIONS.map((sample) => (
                            <button
                              key={sample}
                              type="button"
                              className="sample-chip"
                              disabled={isLoading}
                              onClick={() => submitQuestion(sample)}
                            >
                              {sample}
                            </button>
                          ))}
                        </div>
                      </div>
                    </div>
                  ) : (
                    messages.map((msg) => {
                      if (msg.role === "user") {
                        return (
                          <div className="message-row user" key={msg.id}>
                            <div className="user-bubble">{msg.question}</div>
                          </div>
                        );
                      }

                      if (msg.role === "error") {
                        return (
                          <div className="message-row assistant" key={msg.id}>
                            <div
                              className="assistant-avatar error"
                              aria-hidden="true"
                            >
                              <AlertTriangle size={18} />
                            </div>
                            <div className="error-card" role="alert">
                              <strong>Request failed ({msg.code})</strong>
                              <p>{msg.error}</p>
                              <button
                                type="button"
                                className="retry-button"
                                disabled={isLoading}
                                onClick={() => submitQuestion(msg.question)}
                              >
                                <RotateCcw size={13} /> Retry question
                              </button>
                            </div>
                          </div>
                        );
                      }

                      return <AssistantResponse key={msg.id} data={msg.data} />;
                    })
                  )}

                  {isLoading && (
                    <div className="message-row assistant">
                      <div className="assistant-avatar" aria-hidden="true">
                        <Loader2 size={18} className="spin" />
                      </div>
                      <div className="loading-card">
                        <strong>Analyzing evidence...</strong>
                        <p>
                          Running hybrid retrieval, cross-encoder reranking,
                          relevance gating, and groundedness verification.
                        </p>
                      </div>
                    </div>
                  )}

                  <div ref={endRef} />
                </div>

                {validationError && (
                  <p className="validation-error" role="alert">
                    {validationError}
                  </p>
                )}

                <form className="query-box" onSubmit={handleSubmit} noValidate>
                  <input
                    value={query}
                    onChange={(e) => {
                      setQuery(e.target.value);
                      if (validationError) setValidationError("");
                    }}
                    placeholder="Ask a research question (e.g., How does multi-head attention work?)"
                    disabled={isLoading}
                    aria-label="Research question"
                    maxLength={2000}
                  />
                  <button
                    type="submit"
                    aria-label={isLoading ? "Submitting query" : "Submit query"}
                    disabled={isLoading}
                  >
                    {isLoading ? (
                      <Loader2 size={18} className="spin" />
                    ) : (
                      <ArrowRight size={18} />
                    )}
                  </button>
                </form>
                <p className="prototype-note">
                  Connected to FastAPI backend · Always verify critical claims
                  against the cited source passages
                </p>
                  </>
                )}
              </div>
            </div>
          </div>
        </section>

        <section className="metrics" id="evaluation">
          <div>
            <strong>0.833</strong>
            <span>Mean Recall@5*</span>
          </div>
          <div>
            <strong>0.750</strong>
            <span>MRR*</span>
          </div>
          <div>
            <strong>FAISS</strong>
            <span>Vector Retrieval</span>
          </div>
          <div>
            <strong>RAG</strong>
            <span>Grounded Generation</span>
          </div>
        </section>
        <p className="metric-disclaimer">
          *Previously recorded evaluation results on a 5-query retrieval set;
          re-run evaluation scripts when changing corpus or chunking settings.
        </p>

        <section className="features" id="features">
          <div className="section-heading">
            <span>CORE CAPABILITIES</span>
            <h2>Designed for trustworthy AI research</h2>
            <p>
              Beyond basic document chat: retrieval quality and evidence matter.
            </p>
          </div>

          <div className="feature-grid">
            <article className="feature-card">
              <div className="feature-icon purple">
                <Search />
              </div>
              <h3>Hybrid Retrieval</h3>
              <p>
                Combines semantic FAISS and keyword BM25 retrieval with
                cross-encoder reranking to improve relevant evidence discovery.
              </p>
            </article>

            <article className="feature-card">
              <div className="feature-icon blue">
                <ShieldCheck />
              </div>
              <h3>Relevance Guard</h3>
              <p>
                Fails closed on empty, missing, invalid, or low-relevance scores
                so unsupported queries abstain safely.
              </p>
            </article>

            <article className="feature-card">
              <div className="feature-icon green">
                <FileText />
              </div>
              <h3>Evidence Grounding</h3>
              <p>
                Validates inline citations, evaluates claim groundedness, and
                exposes verification metadata directly in the interface.
              </p>
            </article>
          </div>
        </section>

        <section className="workflow" id="workflow">
          <div className="section-heading">
            <span>PIPELINE</span>
            <h2>From documents to grounded answers</h2>
          </div>
          <div className="pipeline">
            {[
              "Document Ingestion",
              "Chunking & Embeddings",
              "Hybrid Retrieval",
              "Reranking & Guard",
              "Grounded Answer",
            ].map((step, i) => (
              <div className="pipeline-step" key={step}>
                <div className="step-number">0{i + 1}</div>
                <strong>{step}</strong>
                {i < 4 && <ArrowRight className="step-arrow" size={18} />}
              </div>
            ))}
          </div>
        </section>
      </main>

      <footer>
        <div className="brand">
          <div className="brand-icon">
            <BrainCircuit size={20} />
          </div>
          Evidence<span>Pilot</span>
        </div>
        <p>Built to make AI research more grounded, transparent, and useful.</p>
        <a
          href="https://github.com/Harshith-pabbi/EvidencePilot"
          target="_blank"
          rel="noreferrer"
        >
          View source on GitHub <ArrowRight size={15} />
        </a>
      </footer>
    </div>
  );
}

export default App;
