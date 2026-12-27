
import json
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

BACKEND_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BACKEND_DIR / "data" / "processed"
CHUNKS_FILE = DATA_DIR / "chunks.json"
INDEX_FILE = DATA_DIR / "faiss.index"
METADATA_FILE = DATA_DIR / "metadata.json"

DATA_DIR.mkdir(parents=True, exist_ok=True)


class VectorStore:

    def __init__(self):
        self.model = SentenceTransformer(MODEL_NAME)
        self.index = None
        self.metadata = []

    def build_index(self, chunks: list[dict]):

        if not chunks:
            raise ValueError("No chunks provided")

        texts = [chunk["text"] for chunk in chunks]

        embeddings = self.model.encode(
            texts,
            batch_size=32,
            show_progress_bar=True,
            normalize_embeddings=True
        )

        embeddings = np.asarray(
            embeddings,
            dtype=np.float32
        )

        dimension = embeddings.shape[1]

        self.index = faiss.IndexFlatIP(dimension)

        self.index.add(embeddings)

        self.metadata = chunks

        faiss.write_index(
            self.index,
            str(INDEX_FILE)
        )

        with open(
            METADATA_FILE,
            "w",
            encoding="utf-8"
        ) as file:
            json.dump(
                self.metadata,
                file,
                ensure_ascii=False,
                indent=2
            )

        print(f"Indexed {self.index.ntotal} chunks")
        print(f"Embedding dimension: {dimension}")

    def load_index(self):

        if not INDEX_FILE.exists():
            raise FileNotFoundError(
                "FAISS index not found. Build it first."
            )

        self.index = faiss.read_index(
            str(INDEX_FILE)
        )

        with open(
            METADATA_FILE,
            "r",
            encoding="utf-8"
        ) as file:
            self.metadata = json.load(file)

        print("Vector index loaded")

    def search(
        self,
        query: str,
        top_k: int = 5
    ) -> list[dict]:

        if self.index is None:
            raise RuntimeError("Index not loaded")

        if not query.strip():
            raise ValueError("Query cannot be empty")

        query_embedding = self.model.encode(
            [query],
            normalize_embeddings=True
        )

        query_embedding = np.asarray(
            query_embedding,
            dtype=np.float32
        )

        k = min(top_k, self.index.ntotal)

        scores, indices = self.index.search(
            query_embedding,
            k
        )

        results = []

        for score, idx in zip(
            scores[0],
            indices[0]
        ):

            if idx < 0:
                continue

            result = self.metadata[idx].copy()

            result["score"] = float(score)

            results.append(result)

        return results


def build_from_chunks():

    with open(
        CHUNKS_FILE,
        "r",
        encoding="utf-8"
    ) as file:
        chunks = json.load(file)

    store = VectorStore()

    store.build_index(chunks)


if __name__ == "__main__":
    build_from_chunks()
