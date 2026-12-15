import json
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

ROOT = Path("data/processed/chunk_experiments")
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

model = SentenceTransformer(MODEL_NAME)

for config in ["800_120", "500_75"]:
    folder = ROOT / config

    with (folder / "chunks.json").open("r", encoding="utf-8") as f:
        chunks = json.load(f)

    texts = [chunk["text"] for chunk in chunks]

    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True,
    )

    embeddings = np.asarray(embeddings, dtype=np.float32)

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    faiss.write_index(index, str(folder / "faiss.index"))

    with (folder / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=2, ensure_ascii=False)

    print(f"\nConfiguration: {config}")
    print(f"Indexed chunks: {index.ntotal}")
    print(f"Embedding dimensions: {embeddings.shape[1]}")
    print(f"Saved index: {folder / 'faiss.index'}")

print("\nExperimental indexes built. Baseline untouched.")
