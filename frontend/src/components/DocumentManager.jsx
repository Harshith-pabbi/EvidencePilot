import { useEffect, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  FileText,
  Loader2,
  Trash2,
  Upload,
} from "lucide-react";
import { deleteDocument, listDocuments, uploadDocument } from "../api/client";

const MAX_CLIENT_BYTES = 20 * 1024 * 1024;

export default function DocumentManager() {
  const [documents, setDocuments] = useState([]);
  const [selectedFile, setSelectedFile] = useState(null);
  const [loading, setLoading] = useState(true);
  const [uploading, setUploading] = useState(false);
  const [deletingId, setDeletingId] = useState(null);
  const [confirmDeleteId, setConfirmDeleteId] = useState(null);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");

  async function refresh() {
    setLoading(true);
    setError("");
    try {
      const docs = await listDocuments();
      setDocuments(docs);
    } catch (err) {
      setError(err?.message || "Could not load indexed documents.");
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    let active = true;
    listDocuments()
      .then((docs) => {
        if (!active) return;
        setDocuments(docs);
        setError("");
      })
      .catch((err) => {
        if (!active) return;
        setError(err?.message || "Could not load indexed documents.");
      })
      .finally(() => {
        if (!active) return;
        setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  function handleFileChange(event) {
    setError("");
    setNotice("");
    const file = event.target.files?.[0] || null;
    if (!file) {
      setSelectedFile(null);
      return;
    }
    if (!file.name.toLowerCase().endsWith(".pdf")) {
      setSelectedFile(null);
      setError("Only PDF (.pdf) files are supported.");
      return;
    }
    if (file.size > MAX_CLIENT_BYTES) {
      setSelectedFile(null);
      setError("File exceeds the 20 MB upload limit.");
      return;
    }
    setSelectedFile(file);
  }

  async function handleUpload(event) {
    event.preventDefault();
    if (!selectedFile || uploading) return;
    setUploading(true);
    setError("");
    setNotice("");
    try {
      const record = await uploadDocument(selectedFile);
      setNotice(
        `Indexed "${record.filename}" (${record.page_count} pages, ${record.chunk_count} chunks).`
      );
      setSelectedFile(null);
      const input = document.getElementById("pdf-upload-input");
      if (input) input.value = "";
      await refresh();
    } catch (err) {
      setError(err?.message || "Upload failed.");
    } finally {
      setUploading(false);
    }
  }

  async function handleDelete(documentId) {
    setDeletingId(documentId);
    setError("");
    setNotice("");
    try {
      const res = await deleteDocument(documentId);
      setNotice(`Removed "${res.filename}" from the index.`);
      setConfirmDeleteId(null);
      await refresh();
    } catch (err) {
      setError(err?.message || "Failed to delete document.");
    } finally {
      setDeletingId(null);
    }
  }

  return (
    <div className="doc-manager">
      <form className="upload-panel" onSubmit={handleUpload}>
        <div className="upload-panel-header">
          <Upload size={16} />
          <strong>Upload PDF Document</strong>
        </div>
        <p className="upload-hint">
          Upload a text-readable PDF (max 20 MB). Documents are chunked,
          embedded, and added atomically to the FAISS + BM25 index.
        </p>
        <div className="upload-controls">
          <input
            id="pdf-upload-input"
            type="file"
            accept=".pdf,application/pdf"
            onChange={handleFileChange}
            disabled={uploading}
          />
          <button
            type="submit"
            className="upload-button"
            disabled={!selectedFile || uploading}
          >
            {uploading ? (
              <>
                <Loader2 size={14} className="spin" /> Indexing...
              </>
            ) : (
              <>
                <Upload size={14} /> Upload & Index
              </>
            )}
          </button>
        </div>
      </form>

      {error && (
        <div className="doc-alert error" role="alert">
          <AlertTriangle size={14} />
          <span>{error}</span>
        </div>
      )}

      {notice && (
        <div className="doc-alert success" role="status">
          <CheckCircle2 size={14} />
          <span>{notice}</span>
        </div>
      )}

      <div className="doc-list-panel">
        <div className="doc-list-header">
          <strong>Indexed Documents ({documents.length})</strong>
        </div>

        {loading ? (
          <div className="doc-empty">
            <Loader2 size={15} className="spin" /> Loading documents...
          </div>
        ) : documents.length === 0 ? (
          <p className="doc-empty">No indexed documents found.</p>
        ) : (
          <ul className="doc-list">
            {documents.map((doc) => (
              <li className="doc-item" key={doc.document_id}>
                <div className="doc-info">
                  <FileText size={16} />
                  <div>
                    <strong>{doc.filename}</strong>
                    <small>
                      {doc.page_count ?? "?"} pages · {doc.chunk_count ?? 0}{" "}
                      chunks · {doc.status || "indexed"}
                    </small>
                  </div>
                </div>

                {confirmDeleteId === doc.document_id ? (
                  <div className="doc-confirm">
                    <button
                      type="button"
                      className="doc-btn danger"
                      disabled={deletingId === doc.document_id}
                      onClick={() => handleDelete(doc.document_id)}
                    >
                      {deletingId === doc.document_id ? "Removing..." : "Confirm"}
                    </button>
                    <button
                      type="button"
                      className="doc-btn"
                      onClick={() => setConfirmDeleteId(null)}
                    >
                      Cancel
                    </button>
                  </div>
                ) : (
                  <button
                    type="button"
                    className="doc-icon-btn"
                    title="Delete document"
                    aria-label={`Delete ${doc.filename}`}
                    disabled={documents.length <= 1 || deletingId !== null}
                    onClick={() => setConfirmDeleteId(doc.document_id)}
                  >
                    <Trash2 size={14} />
                  </button>
                )}
              </li>
            ))}
          </ul>
        )}
      </div>
    </div>
  );
}
