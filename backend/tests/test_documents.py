import concurrent.futures
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

import app.main as main_module
from app.ingestion.manager import DocumentError, DocumentManager, sanitize_filename


def _make_minimal_pdf(text: str) -> bytes:
    """Create a minimal valid single-page PDF containing readable ASCII text."""
    escaped = (
        text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    )
    stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
    objects = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        (
            b"3 0 obj << /Type /Page /Parent 2 0 R "
            b"/MediaBox [0 0 612 792] /Contents 4 0 R "
            b"/Resources << /Font << /F1 5 0 R >> >> >> endobj\n"
        ),
        (
            f"4 0 obj << /Length {len(stream)} >> stream\n".encode("ascii")
            + stream
            + b"\nendstream endobj\n"
        ),
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
    ]
    buf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(buf))
        buf.extend(obj)
    xref_pos = len(buf)
    buf.extend(f"xref\n0 {len(offsets)}\n".encode("ascii"))
    buf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        buf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    buf.extend(
        f"trailer << /Size {len(offsets)} /Root 1 0 R >>\n"
        f"startxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    return bytes(buf)


class _StubModel:
    def encode(self, texts, batch_size=32, show_progress_bar=False, normalize_embeddings=True):
        vecs = []
        for t in texts:
            low = t.lower()
            v = np.array(
                [
                    1.0 if "transformer" in low else 0.1,
                    1.0 if "retrieval" in low or "faiss" in low else 0.1,
                    1.0 if "quantum" in low else 0.1,
                    0.5,
                ],
                dtype=np.float32,
            )
            v /= np.linalg.norm(v)
            vecs.append(v)
        return np.vstack(vecs)


class _StubVectorStore:
    def __init__(self, metadata):
        self.model = _StubModel()
        self.metadata = list(metadata)
        self.index = None


class _StubHybridRetriever:
    def __init__(self, metadata):
        self._lock = threading.RLock()
        self.vector_store = _StubVectorStore(metadata)
        self.documents = list(metadata)

    def set_corpus(self, docs):
        with self._lock:
            self.documents = list(docs)


class TestDocumentManagerAndAPI(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        initial_chunks = [
            {
                "source": "existing.pdf",
                "page": 1,
                "chunk_id": "chunk_0",
                "text": "The Transformer uses self-attention mechanisms.",
            }
        ]
        self.retriever = _StubHybridRetriever(initial_chunks)
        self.manager = DocumentManager(
            self.retriever,
            upload_dir=self.root / "uploads",
            processed_dir=self.root / "processed",
            index_file=self.root / "processed" / "faiss.index",
            metadata_file=self.root / "processed" / "metadata.json",
            chunks_file=self.root / "processed" / "chunks.json",
            documents_file=self.root / "processed" / "documents.json",
        )
        self.prev_manager = getattr(main_module.app.state, "document_manager", None)
        main_module.app.state.document_manager = self.manager
        self.client = TestClient(main_module.app)

    def tearDown(self):
        main_module.app.state.document_manager = self.prev_manager
        self.tmp.cleanup()

    def test_sanitize_filename_prevents_path_traversal(self):
        self.assertEqual(sanitize_filename("../../evil/secret.pdf"), "secret.pdf")
        self.assertEqual(sanitize_filename("..\\..\\win.pdf"), "win.pdf")
        self.assertNotIn("..", sanitize_filename("a/b/my report (1).pdf"))

    def test_valid_upload_duplicate_and_delete(self):
        pdf = _make_minimal_pdf("Quantum retrieval systems use FAISS vector indexes.")
        resp = self.client.post(
            "/documents/upload",
            files={"file": ("notes.pdf", pdf, "application/pdf")},
        )
        self.assertEqual(resp.status_code, 201)
        doc = resp.json()
        self.assertEqual(doc["filename"], "notes.pdf")
        self.assertEqual(doc["chunk_count"], 1)
        self.assertEqual(doc["status"], "indexed")
        self.assertTrue((self.root / "processed" / "faiss.index").exists())

        # Existing document preserved alongside new one
        docs = self.client.get("/documents").json()["documents"]
        self.assertEqual(len(docs), 2)
        texts = " ".join(c["text"] for c in self.retriever.documents)
        self.assertIn("Transformer", texts)
        self.assertIn("Quantum retrieval", texts)

        # Duplicate rejected with 409
        dup = self.client.post(
            "/documents/upload",
            files={"file": ("copy.pdf", pdf, "application/pdf")},
        )
        self.assertEqual(dup.status_code, 409)

        # Fetch single document
        single = self.client.get(f"/documents/{doc['document_id']}")
        self.assertEqual(single.status_code, 200)

        # Delete uploaded document safely
        deleted = self.client.delete(f"/documents/{doc['document_id']}")
        self.assertEqual(deleted.status_code, 200)
        remaining = self.client.get("/documents").json()["documents"]
        self.assertEqual(len(remaining), 1)
        self.assertEqual(remaining[0]["filename"], "existing.pdf")

        # Cannot delete last remaining document
        last_id = remaining[0]["document_id"]
        blocked = self.client.delete(f"/documents/{last_id}")
        self.assertEqual(blocked.status_code, 400)

    def test_rejects_invalid_extension_signature_empty_corrupt_and_oversized(self):
        # Invalid extension
        r_ext = self.client.post(
            "/documents/upload",
            files={"file": ("notes.txt", b"hello", "text/plain")},
        )
        self.assertEqual(r_ext.status_code, 400)

        # Fake PDF signature
        r_sig = self.client.post(
            "/documents/upload",
            files={"file": ("fake.pdf", b"not a real pdf", "application/pdf")},
        )
        self.assertEqual(r_sig.status_code, 400)

        # Empty file
        r_empty = self.client.post(
            "/documents/upload",
            files={"file": ("empty.pdf", b"", "application/pdf")},
        )
        self.assertEqual(r_empty.status_code, 400)

        # Corrupt PDF starting with %PDF-
        r_corrupt = self.client.post(
            "/documents/upload",
            files={"file": ("corrupt.pdf", b"%PDF-1.4 garbage bytes", "application/pdf")},
        )
        self.assertEqual(r_corrupt.status_code, 400)

        # Oversized PDF (patched cap = 100 bytes)
        pdf = _make_minimal_pdf("Oversized test PDF content.")
        with patch("app.ingestion.manager.get_max_upload_bytes", return_value=100):
            r_big = self.client.post(
                "/documents/upload",
                files={"file": ("big.pdf", pdf, "application/pdf")},
            )
        self.assertEqual(r_big.status_code, 413)

    def test_concurrent_uploads_keep_index_consistent(self):
        pdfs = [
            (f"doc_{i}.pdf", _make_minimal_pdf(f"Document {i} discusses FAISS retrieval."))
            for i in range(4)
        ]

        def do_upload(item):
            name, content = item
            return self.manager.upload_pdf(name, "application/pdf", content)

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(do_upload, pdfs))

        self.assertEqual(len(results), 4)
        self.assertEqual(len(self.manager.list_documents()), 5)
        self.assertEqual(len(self.retriever.documents), 5)
        saved_meta = json.loads(
            (self.root / "processed" / "metadata.json").read_text(encoding="utf-8")
        )
        self.assertEqual(len(saved_meta), 5)


if __name__ == "__main__":
    unittest.main()
